"""Induce roles from neighboring words. Predict role first, then word."""
import ctypes as ct
from pathlib import Path
from time import process_time
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from kn import fit, distributions, new_pairs

lib=ct.CDLL(str(HERE/'exchange.so'))
ivec=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
lib.exchange.argtypes=[ct.c_int]*4+[ivec]*4

def cluster(t,v,k,seed,passes=16):
    # Each word owns a histogram of the neighbor plus a direction bit.
    n=v
    word=t.astype(np.int64)
    near=word
    pairs=np.r_[word[:-1]*(2*n)+near[1:],word[1:]*(2*n)+n+near[:-1]]
    keys,counts=np.unique(pairs,return_counts=True)
    off=np.r_[0,np.bincount(keys//(2*n),minlength=v).cumsum()]
    roles=np.random.default_rng(seed).integers(k,size=v,dtype=np.int32)
    status=lib.exchange(v,k,2*n,passes,off.astype('i'),(keys%(2*n)).astype('i'),counts.astype('i'),roles)
    if status<0: raise MemoryError()
    return np.unique(roles,return_inverse=True)[1].astype(np.uint16)

def prior(t,v,roles):
    counts=np.bincount(t,minlength=v)
    assert counts.min()>0
    return counts/np.bincount(roles,weights=counts)[roles]

def read(name,split='valid'):
    d=HERE.parent/'data'/name
    vocab=(d/'vocab.txt').read_text().splitlines()
    tr,y=(np.fromfile(d/(file+'.bin'),dtype='<u2') for file in ('train',split))
    return vocab,tr,y

SIZES=range(48,193,16)

def train(t,v,sizes=SIZES,passes=16):
    heads=[]
    for k in sizes:
        r=cluster(t,v,k,k+3,passes)
        m=fit(r[t],int(r.max())+1,5)
        heads.append((r,m,prior(t,v,r)))
    # Shared word-word counts at offsets one and two. CSR, rows are cues.
    shared=[]
    for lag in (1,2):
        pair,n=np.unique(t[:-lag].astype(np.int64)*v+t[lag:],return_counts=True)
        offsets=np.r_[0,np.bincount(pair//v,minlength=v).cumsum()]
        shared.append((offsets,(pair%v).astype(np.uint16),n.astype(np.uint32)))
    return heads,shared

def rows(csr,x):
    off,w,n=csr
    start=off[x]
    length=off[x+1]-start
    end=np.cumsum(length)
    slot=np.arange(end[-1])+np.repeat(start-end+length,length)
    return np.repeat(np.arange(len(x)),length),w[slot],n[slot]

def distribute(m,t,batch=128):
    # For each candidate word w, first predict its class r(w). Then split
    # class mass among its members using lexical cues, nearest first.
    heads,shared=m
    streams=[distributions(lm,r[t],batch) for r,lm,_ in heads]
    for i,role_probs in enumerate(zip(*streams)):
        count=len(role_probs[0])
        j=np.arange(i*batch,i*batch+count)
        p=np.zeros((count,len(heads[0][0])))
        cues=[rows(h,t[np.maximum(0,j-d)]) for d,h in enumerate(shared)]
        for (r,lm,base),q in zip(heads,role_probs):
            for lag,(row,w,n),a in zip((1,2),cues,(2,6)):
                # With no earlier token, pass all mass through.
                z=row*q.shape[1]+r[w]
                total=np.bincount(z,weights=n,minlength=q.size).reshape(q.shape)
                unique=np.bincount(z,minlength=q.size).reshape(q.shape)
                coef=q/(total+a*(1+unique))
                coef[j+1<lag]=0
                # The CSR has at most one entry per (batch row, word).
                p[row,w]+=coef.ravel()[z]*n
                q-=coef*total
            p+=q[:,r]*base
        p/=len(heads)
        assert np.allclose(p.sum(1),1,atol=1e-11,rtol=0) and p.min()>0
        yield p

def packed(m):
    heads,shared=m
    size=sum(a.nbytes for row in shared for a in row)
    for r,lm,base in heads:
        size+=r.nbytes+base.nbytes+lm[0].nbytes
        size+=sum(a.nbytes for level in lm[1] for a in vars(level).values())
    return size

def score(model,t,path=None):
    matrix=None if path is None else np.lib.format.open_memmap(
        path.with_suffix('.tmp'),mode='w+',dtype=np.float32,
        shape=(len(t)-1,len(model[0][0][0])))
    guess=np.empty(len(t)-1,dtype=np.uint16)
    bits=np.empty(len(t)-1)
    i=0
    for p in distribute(model,t):
        j=i+len(p)
        bits[i:j]=-np.log2(p[np.arange(len(p)),t[i+1:j+1]])
        guess[i:j]=p.argmax(axis=1)
        if matrix is not None: matrix[i:j]=p
        i=j
    assert i==len(bits)
    if matrix is not None:
        matrix.flush()
        del matrix
        path.with_suffix('.tmp').replace(path)
    return bits,guess

def check():
    # Verify against literal dense conditional counts. Each cue applies
    # an additive prior in the reverse order to our sparse decoder.
    x=np.array([2,1,3,1,3,6,0,2,5,1,4,0,4,1,2,3,0,1,4,5,0,5,6],dtype=np.uint16)
    y=x[::-1].copy()
    m=train(x,7,[3,4])
    full=np.vstack(list(distribute(m,y,batch=5)))
    direct=np.zeros_like(full)
    for r,lm,base in m[0]:
        p=np.vstack(list(distributions(lm,r[y])))
        for j in range(1,len(y)):
            b=base
            for d,a in [(2,6),(1,2)]:
                if j<d: continue
                c=np.bincount(x[d:][x[:-d]==y[j-d]],minlength=len(r))
                tau=a*(1+np.bincount(r,weights=c>0)[r])
                b=(c+tau*b)/(np.bincount(r,weights=c)[r]+tau)
            direct[j-1]+=p[j-1,r]*b
    np.testing.assert_allclose(full,direct/len(m[0]),atol=1e-13,rtol=0)
    print("Dense reference checks passed.")

def show(label,bits,guess,t):
    print(f"{label:13s} n={len(bits):6d} bits={bits.mean():.6f} ppl={2**bits.mean():.4f} hit={100*np.mean(guess==t):.4f}%")

def experiment(name,final):
    vocab,tr,val=read(name)
    v=len(vocab)
    print(name,'V',v)
    started=process_time()
    model=train(tr,v)
    print("fit_cpu_s %.4f packed_arrays_bytes %d"%(process_time()-started,packed(model)))
    export={}
    for split in (('valid','test') if final else ('valid',)):
        y=val if split=='valid' else read(name,split)[2]
        started=process_time()
        path=HERE.parent/'data'/name/('roles_'+split+'.npy')
        bits,guess=score(model,y,path if '--matrix' in sys.argv else None)
        print('eval_cpu_s %.4f'%(process_time()-started))
        show(split,bits,guess,y[1:])
        mask=new_pairs(tr,y)
        show('novel pair',bits[mask],guess[mask],y[1:][mask])
        show('known target',bits[y[1:]!=0],guess[y[1:]!=0],y[1:][y[1:]!=0])
        prefix='valid_' if split=='valid' else ''
        export.update({prefix+'bits':bits,prefix+'guess':guess,prefix+'hit':guess==y[1:]})
        if final:
            np.savez(HERE.parent/'data'/name/'roles.npz',**export)
    if final:
        # Same ten random starts, bypass exchanges. This isolates grouping.
        del model
        control=train(tr,v,passes=0)
        bits,guess=score(control,y)
        show('untrained IDs',bits,guess,y[1:])

if __name__=='__main__':
    check()
    for name in ('austen','shake','torah'):
        if len(sys.argv)==1 or name in sys.argv or '--all' in sys.argv:
            experiment(name,'--final' in sys.argv)
