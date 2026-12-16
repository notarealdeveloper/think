"""Build complete packed representations. No evaluation labels in the normal build."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='6' if k=='OMP_NUM_THREADS' else '1'
import ctypes as ct
from pathlib import Path
import sys, json, time, argparse, math
import numpy as np
from scipy import sparse
import webster
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'race'))
import dictionary
lib=ct.CDLL(str(HERE/'packed.so'))
for func in ['random_words','bundle','scores','cleanup']:
    getattr(lib,func).restype=None
def ptr(*xs):
    return [ct.c_void_p(x.ctypes.data) if x is not None else None for x in xs]
def ids(v): return np.ascontiguousarray(v,dtype='uint32')
def graph(off,words,n):
    x=sparse.csr_matrix((np.ones(len(words),dtype='int32'),words,off),shape=(n,n))
    x.sum_duplicates()
    x.data[:]=1
    x.setdiag(0)
    x.eliminate_zeros()
    return x

def vocabulary(d):
    names=sorted(d)+sorted(set().union(*(set(v) for v in d.values()))-d.keys())
    idx=dict(zip(names,range(len(names))))
    return names,idx

def write(d,names,idx):
    off=np.cumsum([0]+[len(d.get(x,())) for x in names],dtype='uint32')
    src=np.fromiter((idx[y] for x in names for y in d.get(x,())),dtype='uint32')
    tape=np.empty_like(src)
    t=time.perf_counter()
    if lib.write_words(*ptr(tape,off,src),len(names))!=1: raise ValueError('write failed')
    print('set & get seconds',round(time.perf_counter()-t,5),flush=True)
    np.testing.assert_array_equal(tape,src)
    return off,tape

def random(n,width,seed):
    a=np.empty((n,width),dtype='uint64')
    lib.random_words(*ptr(a),n,width,ct.c_uint64(seed))
    return a

def bundle(identity,adj,prev=None,role=None,keep=None):
    n,width=identity.shape
    off,words=adj if isinstance(adj,tuple) else (adj.indptr,adj.indices)
    off,words=ids(off),ids(words)
    if prev is None: prev=identity
    assert len(off)==n+1 and off[0]==0 and off[-1]==len(words)
    assert (np.diff(off.astype('i8'))>=0).all() and (not len(words) or words.max()<n)
    if role is not None: assert len(role)>=np.diff(off).max()
    out=np.empty_like(identity)
    lib.bundle(*ptr(out,prev,identity,role,off,words,keep),n,width)
    return out

def similarity(a,i,j):
    a=np.ascontiguousarray(a,dtype='uint64')
    i,j=ids(i),ids(j)
    assert i.ndim==j.ndim==1 and len(i)==len(j) and max(i.max(),j.max())<len(a)
    v=np.empty(len(i),dtype='int32')
    lib.scores(*ptr(a,i,j,v),len(i),a.shape[1])
    return v

def content(adj,docs):
    # No stopword list. Discard words in over 0.5% of definitions.
    keep=np.asarray(adj.sum(axis=0)).ravel()<=max(8,docs//200)
    y=adj.multiply(keep).tocsr()
    y.eliminate_zeros()
    return y

def readback(a,identity,role,off,tape,limit):
    n,width=a.shape
    sample=ids(np.random.default_rng(136).choice(len(tape),min(limit,len(tape)),replace=False))
    q=ids(np.searchsorted(off,sample,side='right')-1)
    j=ids(sample-off[q])
    gold=tape[sample]
    above=np.empty_like(q)
    tie=np.empty_like(q)
    lib.cleanup(*ptr(a,identity,role,q,j,gold,above,tie),len(q),n,width)
    assert tie.min()>0
    hit=(above==0)/tie
    print('readback',len(hit),n,round(hit.mean(),6),'mean reciprocal rank',
          round(np.mean(1/(above+(tie+1.)/2)),6),flush=True)
    return np.c_[q,j,gold,above,tie]

def build(source,seed=19,width=512,scrub=False):
    t=time.perf_counter()
    d=dictionary.definitions() if source=='sudo' else webster.definitions()
    names,idx=vocabulary(d)
    n=len(names)
    folder=HERE/'data'/f'{source}-{seed}{"-scrub" if scrub else ""}'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'names.json').write_text(json.dumps([len(d),names]))
    print(source,len(d),'words',n,'symbols',width*64,'bits',seed,'scrub',scrub,flush=True)
    off,tape=write(d,names,idx)
    print('tape',len(tape),'prep',round(time.perf_counter()-t,4),flush=True)
    def save(label,a,start):
        print(label,round(time.perf_counter()-start,4),flush=True)
        np.save(folder/(label+'.npy'),a)
    t=time.perf_counter()
    z=random(n,width,seed)
    if not scrub:
        save('id',z,t)
    if not scrub and seed==19:
        roles=random(int(np.diff(off).max()),width,seed^0x624bcfe)
        t=time.perf_counter()
        x=bundle(z,(off,tape),role=roles)
        save('position',x,t)
        np.save(folder/'readback.npy',readback(x,z,roles,off,tape,256 if source!='sudo' else len(tape)))
        del x
    a=graph(off,tape,n)
    a=content(a,len(d))
    if scrub:
        from audit import erase
        a=erase(a,names)
    sparse.save_npz(folder/'links.npz',a)
    if not scrub and seed==19:
        t=time.perf_counter()
        x=bundle(z,a)
        save('bag',x,t)
        del x
    g=a.maximum(a.T).tocsr()
    # About half a standard deviation of self-evidence before thresholding.
    keep=ids([math.isqrt(int(i))//2 for i in np.diff(g.indptr)])
    x=z
    for step in range(1,3):
        t=time.perf_counter()
        x=bundle(z,g,x,keep=keep)
        save('hop'+str(step),x,t)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',choices=('sudo','webster'))
    p.add_argument('--seed',type=int,default=19)
    p.add_argument('--width',type=int,choices=range(1,513),default=512)
    p.add_argument('--scrub',action='store_true')
    args=p.parse_args()
    build(**vars(args))
