"""Compile frozen count tables and test C integer predictions."""
import ctypes as C
import sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from kn import discounts, windows

score = C.CDLL(sys.argv[1]).score
score.argtypes = [C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p]
score.restype = None

def tables(train):
    for k in range(5):
        seq = windows(train,k+1,12)
        if k==4:
            keys,c = np.unique(seq,return_counts=True)
        else:
            longer = np.unique(windows(train,k+2,12))
            keys,c = np.unique(longer & ((1<<(12*(k+1)))-1),return_counts=True)
        history,freq = np.unique(seq >> 12,return_counts=True)
        count = freq[np.searchsorted(history,keys>>12)]
        assert c.max()<65536
        yield keys,c,count

def encode(c,method,hi=None):
    # 16 positive levels. Zero means the record is absent.
    if method.startswith('fit-'):
        # Scale each quantizer using only training counts. Search integer
        # ceilings for minimum generalized KL divergence, pooling equal counts.
        kind = method[4:]
        x,mult = np.unique(c,return_counts=True)
        def loss(h):
            b,i = encode(x,kind,h)
            y = b[i]
            return np.sum(mult*(x*np.log(x/y)+y-x))
        end = max(16,int(x.max()))
        return encode(c,kind,min(range(16,end+1),key=loss))
    hi = hi or max(16,int(c.max()))
    if method=='cap':
        return np.arange(1,17),np.minimum(c,16)-1
    space = np.linspace if method=='linear' else np.geomspace
    book = np.rint(np.r_[1,2,3,space(4,hi,13)]).astype(int)
    # Round at arithmetic or geometric midpoints.
    if method=='linear':
        code = np.searchsorted(book[1:]+book[:-1],2*c)
    else:
        code = np.searchsorted(book[1:]*book[:-1],c*c)
    return book,code

def compile_model(tab,v,method,minfreq):
    mode={'full':0,'mixed':1}.get(method,2)
    off=[0]
    books,discs,parts,raw=[],[],[],[]
    for k,(keys,c,freq) in enumerate(tab):
        discs.append(discounts(c) if k else np.zeros(4))
        keep = (freq >= (minfreq if k>=2 else 1))
        book,code = encode(c,method)
        books.append(book)
        if mode==0:
            x=keys
            raw.append(c[keep].astype(np.uint16))
        elif mode==1 and k<4:
            x=(keys<<16)|c.astype(np.uint64)
        else:
            x=(keys<<4)|code.astype(np.uint64)
        parts.append(x[keep])
        off.append(off[-1]+keep.sum())
    d = np.rint(np.array(discs)*2**20).astype(np.uint32)
    header = [np.array([mode,v]+off,np.uint32),d,np.array(books,np.uint16)]
    return b''.join(a.tobytes() for a in header+parts+raw)

def run(name):
    path=here.parent/'data'/name
    train,test=(np.fromfile(path/(s+'.bin'),'<u2') for s in ('train','test'))
    v=len((path/'vocab.txt').read_text().splitlines())
    assert max(test.max(),train.max()) < v <= 4096
    tab=list(tables(train))
    baseline=np.load(path/'kn.npz')
    results=np.empty((len(test)-1,3),np.uint64)
    for method in ('full','linear','cap','fit-linear','fit-log','log','mixed'):
        for threshold in ((1,2,3,5,10,25) if method in ('log','mixed') else (1,)):
            blob=compile_model(tab,v,method,threshold)
            score(blob,len(test),test.ctypes.data,results.ctypes.data)
            weight,total,top=results.T
            bits=np.log2(total/weight)
            if method=='full':
                assert abs(bits.mean()-baseline['bits'].mean())<1e-4
            assert np.max(np.abs(total/2**40-1))<1e-5
            print(name,method,threshold,len(blob),'%.6f %.4f %.4f' %
                  (bits.mean(),2**bits.mean(),100*np.mean(top==test[1:])))

print('stream method min_history_count bytes bits ppl hit_pct')
for name in sys.argv[2:]:
    run(name)
