"""Reproduce the count-only predictor and controlled causal adaptations."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import ctypes as c
import argparse
from time import process_time
import numpy as np
HERE=Path(__file__).resolve().parent
U,P=c.c_uint,c.c_void_p
Q=1<<28
lib=c.CDLL(str(HERE/'seq.so'))
for f,args,ret in [
    ('seq_new',[U,U],P),('seq_bytes',[P],c.c_size_t),('seq_rows',[P],U),
    ('seq_free',[P],None),('train',[P,P,U],None),('read_rows',[P,P,U,U,U,P],None),
    ('batch',[P,P,U,U,P,P,U,U,U],None)]:
    fn=getattr(lib,f)
    fn.argtypes=args
    fn.restype=ret

def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data

def score(a,t):
    z=a.sum(1,dtype='uint64')
    p=a[np.arange(len(a)),t[1:]]/z
    assert a.shape[0]==len(t)-1 and a.dtype==np.uint32
    assert np.all((z>Q*.99)&(z<Q*1.01)) and np.all((0<p)&(p<=1))
    return p,a.argmax(1).astype('uint16')

def get_words(d,key):
    return np.fromfile(d/(key+'.bin'),dtype='<u2')

def literal(d,tr,v,splits,k):
    m=lib.seq_new(v,k)
    assert m
    tic=process_time()
    lib.train(m,ptr(tr),len(tr))
    print('integer order',k,'fit_s %.4f'%(process_time()-tic),
          'rows',lib.seq_rows(m),'allocated_bytes',lib.seq_bytes(m))
    for key,t in splits.items():
        out=np.lib.format.open_memmap(d/('literal_'+key+'.npy'),mode='w+',shape=(len(t)-1,v),dtype='uint32')
        tic=process_time()
        lib.read_rows(m,ptr(t),len(t),v,8,ptr(out))
        p,guess=score(out,t)
        print(key,'read_s %.4f'%(process_time()-tic),'ppl %.4f'%np.exp(-np.log(p).mean()),
              'hit %.4f'%(100*np.mean(guess==t[1:])))
        del out
    lib.seq_free(m)

def table(d,kind,split,n,v):
    if kind=='native':
        raw=d/('native_'+split+'.bin')
        assert raw.stat().st_size==4*n*v,raw
        return np.memmap(raw,dtype='<u4',mode='r',shape=(n,v))
    a=np.load(d/(kind+'_'+split+'.npy'),mmap_mode='r')
    assert a.shape==(n,v)
    if kind in ('transformer','roles'):
        assert np.allclose(a.sum(1),1,atol=1e-5)
    return a

def blend(d,parts,weights,key,t,v):
    a=np.empty((len(t)-1,v),dtype=np.uint32)
    parts=[table(d,b,key,len(a),v) for b in parts]
    for i in range(0,len(a),256):
        s=slice(i,i+256)
        b=np.zeros_like(a[s],dtype='float64')
        for src,w in zip(parts,weights):
            sub=src[s]
            b+=sub*((w*Q)/sub.sum(1,dtype='float64'))[:,None]
        a[s]=np.maximum(1,np.rint(b))
    return a

def choose(d,parts,t,v):
    # A validation grid only. No gradients. Identical grid for both families.
    if len(parts)==1: return [1.]
    assert len(parts) in (2,3)
    p=[]
    for b in parts:
        z=table(d,b,'valid',len(t)-1,v)
        p.append(z[np.arange(len(z)),t[1:]]/z.sum(1,dtype='float64'))
    if len(p)==3:
        grid=((a/20,b/20,(20-a-b)/20) for a in range(21) for b in range(21-a))
        return min(grid,key=lambda w:-np.log(sum(g*r for g,r in zip(w,p))).mean())
    loss=lambda a:-np.log(a*p[0]+(1-a)*p[1]).mean()
    a=min(np.arange(101)/100,key=loss)
    return [a,1-a]

def view(label,p,g,t,mask=None):
    b=-np.log2(p)
    print('%-12s ppl %8.3f  bits %.5f  hit %6.3f%%'%(label,2**b.mean(),b.mean(),100*(g==t[1:]).mean()),end=' ')
    if mask is not None:
        print('novel2 %.3f known %.3f'%(2**b[mask].mean(),2**b[t[1:]!=0].mean()),end='')
    print()

def evaluate(d,splits,freq,method,valid_only=False):
    v=len(freq)
    parts=method.split('+')
    weights=choose(d,parts,splits['valid'],v)
    print(method,'weights',np.round(weights,3))
    rule=np.zeros((3,1024),dtype=np.uint32)
    record={}
    for key,t in splits.items():
        if valid_only and key=='test': break
        fit=key=='valid'
        if not fit: mask=np.load(d/'kn.npz')['new2']
        a=blend(d,parts,weights,key,t,v)
        p,g=score(a,t)
        view(key+' base',p,g,t,None if fit else mask)
        if not fit: record.update(base=-np.log2(p),base_guess=g)
        for stage,prior in enumerate([12,4,3]):
            tic=process_time()
            def run(learn):
                lib.batch(ptr(a),ptr(t),len(t),v,ptr(freq),ptr(rule),stage,learn,prior)
            if fit: run(1)
            run(0)
            elapsed=process_time()-tic
            p,g=score(a,t)
            if not fit:
                print(' %.4fs'%elapsed,end=' ')
                view(('reliability','recent','context')[stage],p,g,t,mask)
                record['s'+str(stage)]=-np.log2(p)
                record['guess'+str(stage)]=g
            else: print('fit+apply_s %.3f'%elapsed,end=' ')
        if fit: print()
        else:
            record.update(bits=-np.log2(p),hit=g==t[1:])
            np.savez(d/('run_'+method+'.npz'),rule=rule,**record)
        del a

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',default=['austen','shake','torah'])
    parser.add_argument('--methods',nargs='+',default=['literal','literal+roles','transformer','literal+transformer'])
    parser.add_argument('--reuse',action='store_true')
    parser.add_argument('--order',type=int,default=5)
    args=parser.parse_args()
    for name in args.datasets:
        print('\n',name)
        d=HERE/'data'/name
        tr=get_words(d,'train')
        v=len((d/'vocab.txt').read_text().splitlines())
        splits={k:get_words(d,k) for k in ('valid','test')}
        assert max(map(np.max,[tr,*splits.values()]))<v and 2<=args.order<=9
        freq=np.bincount(tr,minlength=v).astype(np.uint32)
        if not args.reuse: literal(d,tr,v,splits,args.order)
        for method in args.methods: evaluate(d,splits,freq,method)
if __name__=='__main__': main()
