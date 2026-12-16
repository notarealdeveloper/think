"""Run from this directory after building prefix.so. No file names reach a model."""
import os
for var in "OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS".split():
    os.environ[var] = "1"

from collections import Counter, defaultdict
import ctypes as C
from hashlib import sha256
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB

ROOTS = ["/usr/share", "/usr/include", "/usr/lib/python3/dist-packages"]
LABELS = "h py pm js css json csv xml svg html desktop png pdf".split()
N, K, CAP = len(LABELS), 3, 64
B = 1024
clock = time.process_time_ns

def collect():
    # Limit the influence of any one vendor. Keep the lowest content
    # hashes within each (class, top-level subdirectory) bucket.
    buckets = defaultdict(set)
    owner = {}
    conflicts = set()
    for root in ROOTS:
        for directory, _, files in os.walk(root):
            group = root + '/' + os.path.relpath(directory, root).split('/')[0]
            for filename in files:
                ext = os.path.splitext(filename)[1][1:].lower()
                if ext not in LABELS:
                    continue
                f = Path(directory,filename)
                if f.is_symlink() or not f.is_file():
                    continue
                with f.open('rb') as fp:
                    data = fp.read(B)
                if len(data) < 64:
                    continue
                key = (LABELS.index(ext),group)
                if owner.setdefault(data,key) != key:
                    conflicts.add(data)
                buckets[key].add(data)
    rows = []
    for (y,g), values in sorted(buckets.items()):
        for b in sorted(values-conflicts,key=lambda p:sha256(p).digest())[:CAP]:
            rows.append((y,g,b))
    return rows

def folds(y,groups,seed=42):
    # A deterministic grouped three-way partition. Optimize balance using
    # counts alone. No contents or model predictions enter this search.
    names, ids = np.unique(groups,return_inverse=True)
    counts = np.zeros((len(names), N),dtype=int)
    np.add.at(counts,(ids,y),1)
    goal = counts.sum(0) / K
    if np.min((counts>0).sum(0)) < K:
        raise SystemExit("Need at least three distinct source groups per extension.")
    r = np.random.default_rng(seed)
    options = r.integers(K,size=(8192,len(names)))
    totals = np.stack([(options==i).astype(int)@counts for i in range(K)],axis=1)
    loss = ((totals / goal - 1)**2).sum((1,2)) + 100 * (totals==0).sum((1,2))
    selected = loss.argmin()
    assert totals[selected].min() > 0
    return options[selected][ids]

def macro(y,p):
    return np.bincount(y[y==p],minlength=N) / np.bincount(y,minlength=N)

def magic_bytes(data):
    # Unix file(1)'s MIME output on exactly the same prefix. We map
    # ambiguous MIME results by training-fold balanced class frequencies.
    lib = C.CDLL('libmagic.so.1')
    ptr = C.c_void_p
    for name,args,result in [
        ('open',[C.c_int],ptr),('load',[ptr,C.c_char_p],C.c_int),
        ('buffer',[ptr,ptr,C.c_size_t],C.c_char_p),('close',[ptr],None)]:
        f = getattr(lib,'magic_'+name)
        f.argtypes, f.restype = args, result
    ctx = lib.magic_open(0x10)  # MAGIC_MIME_TYPE
    if not ctx or lib.magic_load(ctx,None): raise RuntimeError('libmagic unavailable')
    before = clock()
    values = [lib.magic_buffer(ctx,d,len(d)) or b'unknown' for d in data]
    print(f'libmagic prefix CPU {(clock()-before)/len(data)/1000:.3f} us/file')
    lib.magic_close(ctx)
    return np.array(values)

def bench(fn,n,repeats,loops):
    vals = []
    fn()
    for _ in range(repeats):
        before = clock()
        for _ in range(loops):
            fn()
        vals.append((clock()-before)/loops/n/1000)
    return statistics.median(vals)

def tokenize(data):
    lib = C.CDLL('./prefix.so')
    if not lib.init_prefix(): raise RuntimeError('schema too small')
    c = C.c_void_p
    for name in ['prefix_batch','score_batch']:
        f = getattr(lib,name)
        f.argtypes, f.restype = [C.c_size_t,c,c],None
    n = len(data)
    arr = (C.c_char_p*n)(*data)
    x = np.zeros(n,dtype=np.uint64)
    y = np.zeros(n,dtype=np.int32)
    token = lambda: lib.prefix_batch(n,arr,x.ctypes.data)
    score = lambda: lib.score_batch(n,x.ctypes.data,y.ctypes.data)
    print(f'encode CPU {bench(token,n,7,2):.3f} us/file')
    print(f'fixed head CPU {bench(score,n,7,100):.3f} us/file')
    return x,y

class Centroids(C.Structure):
    _fields_=[('mean',C.c_uint16 * (13*64)), ('norm',C.c_int32 * 13)]

def train_c(tokens,y,tr,te):
    lib=C.CDLL('./prefix.so')
    ptr=C.c_void_p
    lib.fit.argtypes=[ptr,C.c_size_t,ptr,ptr]
    lib.predict.argtypes=[ptr,C.c_size_t,ptr,ptr,C.c_int]
    lib.predict.restype=None
    m=Centroids()
    train=tokens[tr]
    labels=y[tr].astype(np.int32)
    test=tokens[te]
    out=np.empty(len(test),dtype=np.int32)
    def learn():
        ok=lib.fit(C.byref(m),len(train),train.ctypes.data,labels.ctypes.data)
        assert ok
    def score(prior):
        lib.predict(C.byref(m),len(test),test.ctypes.data,out.ctypes.data,prior)
    train_ms=bench(learn,1,5,10)/1000
    us=bench(lambda:score(1),len(test),5,5)
    score(0)
    mean=out.copy()
    score(1)
    return mean,out,train_ms,us

def main():
    print(platform.machine(),platform.python_version(),'NumPy',np.__version__,'sklearn',sklearn.__version__)
    y,g,prefix = zip(*collect())
    y,g = np.array(y),np.array(g)
    fold = folds(y,g)
    print(len(y),'prefixes',len(set(g)),'groups',np.bincount(fold),'fold sizes')
    assert len(set(prefix))==len(prefix)
    h=sha256()
    for data,c,f in zip(prefix,y,fold):
        h.update(sha256(data).digest()+bytes([c,f]))
    print('corpus/split SHA-256',h.hexdigest())
    tokens,fixed = tokenize(prefix)
    print('unique 64-bit tokens',len(set(tokens)))
    # Tabulate best possible in-sample ordinary accuracy from a single
    # token. Collisions between labels cannot be fixed by any new head.
    pairs = defaultdict(Counter)
    for t,c in zip(tokens,y): pairs[t][c]+=1
    print('oracle memorization ceiling %.2f%%' % (100*sum(max(v.values()) for v in pairs.values())/len(y)))
    magic=magic_bytes(prefix)
    X = np.unpackbits(tokens.astype('<u8').view(np.uint8).reshape(-1,8),axis=1,bitorder='little').astype(np.int32)
    raw=np.array([b.decode('latin1') for b in prefix],dtype=object)
    rng=np.random.default_rng(31)
    pred={'random':rng.integers(N,size=len(y)), 'fixed':fixed}
    costs=Counter()
    for f in range(K):
        tr,te=fold!=f,fold==f
        assert not set(g[tr]) & set(g[te])
        def record(name,p):
            pred.setdefault(name,np.full(len(y),-1))[te]=p
        counts=np.bincount(y[tr])
        table={}
        for m in set(magic[tr]):
            freq=np.bincount(y[tr & (magic==m)],minlength=N)
            table[m]=(freq/counts).argmax()
        record('magic',[table.get(m,counts.argmax()) for m in magic[te]])
        for name,Z in [('random+mean',rng.integers(2,size=X.shape,dtype=np.int32)),('mean',X)]:
            # Integer nearest centroid with 8 fractional bits.
            a,b=Z[tr],y[tr]
            before=clock()
            proto=np.stack([a[b==j].sum(0)*256//counts[j] for j in range(N)]).astype(np.int32)
            bias=(proto**2).sum(1,dtype=np.int32)
            costs[name+' fit']+=clock()-before
            record(name,(512*Z[te]@proto.T-bias).argmax(1))
        cm,prior,t_fit,t_us=train_c(tokens,y,tr,te)
        assert (cm==pred['mean'][te]).all()
        record('fixed+mean',prior)
        costs['C prior fit']+=t_fit*1e6
        costs['C prior score']+=t_us*te.sum()*1000
        for name,Z in [('linear',X),('grams',raw)]:
            model=LinearSVC(random_state=42,class_weight='balanced',dual='auto',max_iter=5000)
            a,b=Z[tr],y[tr]
            test=Z[te]
            before=clock()
            if name=='grams':
                vec=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,sublinear_tf=True)
                a=vec.fit_transform(a)
            model.fit(a,b)
            costs[name+' fit']+=clock()-before
            costs[name+' coefficients']+=model.coef_.nbytes+model.intercept_.nbytes
            before=clock()
            if name=='grams':
                test=vec.transform(test)
            out=model.predict(test)
            costs[name+' score']+=clock()-before
            record(name,out)
            if name=='grams':
                record('grams+NB',ComplementNB().fit(a,b).predict(test))
    print('method         micro% macro% text-only-macro%  fold-macro%')
    for name,p in pred.items():
        assert min(p)>=0
        m=macro(y,p)
        foldscores=' '.join(f'{100*macro(y[fold==f],p[fold==f]).mean():5.1f}' for f in range(K))
        print(f'{name:14s} {100*np.mean(p==y):5.2f} {100*m.mean():6.2f} {100*m[:-2].mean():14.2f}   {foldscores}')
    print('class count',*pred)
    for j,label in enumerate(LABELS):
        print(label,sum(y==j),*(f'{100*macro(y,p)[j]:.1f}' for p in pred.values()))
    print('average training CPU ms, coefficients bytes/model or scoring us/file')
    for k,v in sorted(costs.items()):
        print(k,f'{v/(K*1e6 if k.endswith("fit") else K if k.endswith("coefficients") else 1000*len(y)):.3f}')
    print('fixed head most common errors', Counter((LABELS[a],LABELS[b]) for a,b in zip(y,fixed) if a!=b).most_common(5))
if __name__=='__main__':
    main()
