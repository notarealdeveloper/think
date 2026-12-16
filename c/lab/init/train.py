"""Same one-block pointer Transformer. Only the file embedding initializer varies."""
import os
import argparse
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k] = '1'
from pathlib import Path
from time import process_time
import numpy as np

ROOT = Path(__file__).resolve().parent
N, D, H, B, STEPS = 1024, 64, 32, 64, 256
TEST = 1024
SNAPS = (0, 1, 8, 32, 128, STEPS)
SEEDS = (17, 42, 99, 123, 857)
KINDS = ('random','shuffled','bits','ranks','two_scalars','anchored','tails')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--transfer',action='store_true',help='Replace the held-out locale tokens with documentation and header tokens')
parser.add_argument('--calibrate',action='store_true',help='Transfer with an independent unlabeled reference histogram')
parser.add_argument('--freeze',action='store_true',help='Keep file rows fixed, still learn commands and weights')
args = parser.parse_args() if __name__=='__main__' else parser.parse_args([])
if args.calibrate:
    args.transfer = True
original = np.loadtxt(ROOT/'files.tsv',dtype=np.int64)
stat = original
if args.transfer:
    docs = np.loadtxt(ROOT/'docs.tsv',dtype=np.int64)
    assert not set(map(tuple,original)) & set(map(tuple,docs))
    stat = np.vstack([original[:N],docs])
if args.freeze or args.transfer:
    KINDS = ('bits','ranks','two_scalars','anchored','tails')
codes = np.loadtxt(ROOT/('transfer.tsv' if args.transfer else 'encoded.tsv'),dtype=np.uint64)
if args.calibrate:
    ref = np.loadtxt(ROOT/'calibration.tsv',dtype=np.int64)
    assert len(set(map(tuple,ref))) == N//2
    assert not set(map(tuple,np.vstack([original,docs]))) & set(map(tuple,ref))
    codes[N:] = np.loadtxt(ROOT/'calibrated.tsv',dtype=np.uint64)[N:]
assert len(stat) == 2*N and len(set(map(tuple,stat))) == 2*N
assert np.all((codes[:,0] & 0xffffffff) == stat[:,0])
assert np.all((codes[:,0] >> 32) == stat[:,1])

def inputs():
    shifts = np.arange(64,dtype=np.uint64)
    bits, ranks, tails = [((2*((col[:,None]>>shifts)&1).astype('f'))-1) for col in codes[:,:3].T]
    # A strong cheap baseline, same empirical ranks but no thermometer expansion.
    pct = np.column_stack([np.searchsorted(np.sort(c[:N]), c) for c in stat.T])/N
    if args.calibrate:
        pct[N:] = np.column_stack([np.searchsorted(np.sort(c),x) for c,x in zip(ref.T,stat[N:].T)])/len(ref)
    assert np.all((ranks.reshape(-1,2,32)>0).sum(2) == np.floor(32*pct))
    counts = ((codes[:,3,None] >> np.array([0,11],dtype=np.uint64)) & 2047).astype(np.int32)
    assert np.array_equal(counts, N*pct)
    scalars = (2*counts-N)/N
    scalars = np.tile(np.column_stack([scalars,-scalars]), (1,16)).astype('f')
    anchored = np.tile(np.column_stack([scalars[:,:4],np.ones((2*N,2)),-np.ones((2*N,2))]),(1,8)).astype('f')
    cuts = (np.arange(1,32,2)**2+1)//2
    assert np.all((tails.reshape(-1,2,32)>0).sum(2) == np.searchsorted(
        np.sort(np.r_[cuts,N-cuts]),pct*N,side='right'))
    return bits,ranks,scalars,anchored,tails
BITS,RANKS,SCALARS,ANCHORED,TAILS = inputs()

def batch(rng,b,n,offset,table=stat):
    # Reject repeated rows and ties at the requested extreme. Every
    # command has exactly b/4 trials. Do not sort the candidate list.
    cmd = np.arange(b)%4
    rng.shuffle(cmd)
    ids = np.empty((b,n),dtype=np.int64)
    targets = np.empty(b,dtype=np.int64)
    missing = np.arange(b)
    while len(missing):
        a = rng.integers(offset,N+offset,size=(len(missing),n))
        c = cmd[missing]
        s = table[a, (c//2)[:,None]] * (1-2*(c%2))[:,None]
        ok = ((s == s.max(1,keepdims=True)).sum(1)==1)
        ok &= (np.diff(np.sort(a,axis=1),axis=1)!=0).all(1)
        ids[missing[ok]] = a[ok]
        targets[missing[ok]] = s[ok].argmax(1)
        missing = missing[~ok]
    return np.column_stack([cmd+2*N,ids]),targets

def initialize(seed,kind):
    # Separate streams keep all non-file parameters bit-identical.
    rng = np.random.default_rng(seed)
    normal = lambda a,b: rng.standard_normal((a,b),dtype=np.float32)/np.float32(a**.5)
    cmd = rng.choice([-1,1],size=(4,D)).astype('f')
    weights = [normal(D,3*H),normal(H,D),normal(D,D),normal(D,D),normal(D,D)]
    files = {'random':rng.choice([-1,1],size=(2*N,D)).astype('f'),
             'shuffled':RANKS[rng.permutation(2*N)],'bits':BITS,
             'ranks':RANKS,'two_scalars':SCALARS,'anchored':ANCHORED,'tails':TAILS}[kind]
    return [np.vstack([files,cmd])]+weights

def swap(a): return a.swapaxes(-1,-2)
def softmax(a):
    exp = np.exp(a-a.max(-1,keepdims=True))
    return exp/exp.sum(-1,keepdims=True)

def norm(x):
    x = x-x.mean(-1,keepdims=True)
    scale = 1/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)
    return x*scale,scale

def backnorm(g,x,scale):
    return scale*(g-g.mean(-1,keepdims=True)-x*(g*x).mean(-1,keepdims=True))

def outer(x,g):
    return x.reshape(-1,x.shape[-1]).T @ g.reshape(-1,g.shape[-1])

def model(params,ids,target=None):
    e,w,o,u,v,r = params
    x = e[ids]
    q,k,z = np.split(x@w,3,axis=-1)
    p = softmax((q @ swap(k))*(H**-.5))
    mix = p@z
    h,hs = norm(x+mix@o)
    f = np.maximum(0,h@u)
    y,ys = norm(h+f@v)
    # Bilinear pointer from command position to one of the files.
    query = y[:,0]@r
    s = (query[:,None,:]*y[:,1:]).sum(-1)*(D**-.5)
    if target is None: return s
    prob = softmax(s)
    row = np.arange(len(s))
    loss = -np.log(prob[row,target]).mean()
    prob[row,target] -= 1
    ds = prob*(D**-.5/len(s))
    dq = (ds[:,:,None]*y[:,1:]).sum(1)
    dr = y[:,0].T @ dq
    dy = np.empty_like(y)
    dy[:,0] = dq@r.T
    dy[:,1:] = ds[:,:,None]*query[:,None,:]
    dg = backnorm(dy,y,ys)
    dv = outer(f,dg)
    df = (dg@v.T)*(f>0)
    du = outer(h,df)
    dh = backnorm(dg+df@u.T,h,hs)
    do = outer(mix,dh)
    dm = dh@o.T
    dz = swap(p)@dm
    dp = dm@swap(z)
    da = p*(dp-(dp*p).sum(-1,keepdims=True))*(H**-.5)
    dpre = np.concatenate([da@k,swap(da)@q,dz],axis=-1)
    dw = outer(x,dpre)
    dx = dh+dpre@w.T
    de = np.zeros_like(e)
    np.add.at(de,ids,dx)
    return loss,[de,dw,do,du,dv,dr]

def check():
    rng = np.random.default_rng(123)
    ids,target = batch(rng,12,8,0)
    params = [a.astype('d') for a in initialize(13,'ranks')]
    loss,grads = model(params,ids,target)
    for a,g in zip(params,grads):
        v = np.unravel_index(np.abs(g).argmax(),g.shape)
        h = 1e-6
        a[v]+=h
        hi = model(params,ids,target)[0]
        a[v]-=2*h
        lo = model(params,ids,target)[0]
        a[v]+=h
        np.testing.assert_allclose((hi-lo)/(2*h),g[v],rtol=2e-5,atol=1e-7)
    perm = rng.permutation(8)
    a = model(params,ids)
    b = model(params,ids[:,np.r_[0,perm+1]])
    np.testing.assert_allclose(b,a[:,perm],atol=1e-10)

def evaluate(params,case):
    x,t = case
    s = np.concatenate([model(params,xx) for xx in np.split(x,len(x)//B)])
    return (s.argmax(1)==t).reshape(-1).mean()

def run(seed,kind,train,tests):
    params = initialize(seed,kind)
    m = [np.zeros_like(a) for a in params]
    v = [np.zeros_like(a) for a in params]
    first_fixed = 0 if args.freeze else N
    start = params[0][first_fixed:2*N].copy()
    cpu = 0
    for step in range(STEPS+1):
        if step in SNAPS:
            yield [evaluate(params,case) for case in tests]+[cpu]
        if step == STEPS: break
        then = process_time()
        _,grad = model(params,*train[step])
        if args.freeze:
            grad[0][:2*N] = 0
        for a,g,mi,vi in zip(params,grad,m,v):
            mi *= .9
            mi += .1*g
            vi *= .999
            vi += .001*g*g
            a -= .003*(mi/(1-.9**(step+1)))/(np.sqrt(vi/(1-.999**(step+1)))+1e-8)
        cpu += process_time()-then
    assert np.array_equal(params[0][first_fixed:2*N], start)

def fixed(case):
    ids,t = case
    cmd = ids[:,0]-2*N
    sign = (1-2*(cmd%2))[:,None]
    col = (cmd//2)[:,None]
    # Hand-set query weights +/- 2**i on selected bit plane, zero elsewhere.
    # Centering at zero adds an irrelevant constant. Use int64 to avoid overflow.
    exp = np.arange(32,dtype=np.int64)
    binary = BITS.astype(np.int64).reshape(-1,2,32)
    ranks = RANKS.astype(np.int64).reshape(-1,2,32)
    exact = (binary[ids[:,1:],col] @ (1<<exp))*sign
    coarse = ranks[ids[:,1:],col].sum(-1)*sign
    assert np.all(exact.argmax(1)==t)
    tail = TAILS.astype(np.int64).reshape(-1,2,32)[ids[:,1:],col].sum(-1)*sign
    def report(s):
        return [(s.argmax(1)==t).mean(),((s==s.max(1,keepdims=True)).sum(1)>1).mean()]
    return np.array([1.,*report(coarse),*report(tail)])

def main():
    check()
    print("transfer",args.transfer,"freeze",args.freeze,"calibrate",args.calibrate)
    print('gradient and permutation tests passed',flush=True)
    all_runs,controls = [],[]
    for seed in SEEDS:
        rng = np.random.default_rng(1000+seed)
        tests = [batch(rng,TEST,8,0),batch(rng,TEST,8,N,original),batch(rng,TEST,32,N,original)]
        train = [batch(rng,B,8,0) for _ in range(STEPS)]
        if args.transfer:
            out = np.random.default_rng(2000+seed)
            tests[1:] = [batch(out,TEST,8,N),batch(out,TEST,32,N)]
        controls.append([fixed(c) for c in tests])
        rows = []
        for kind in KINDS:
            a = np.array(list(run(seed,kind,train,tests)))
            rows.append(a)
            print(seed,kind,'novel-8 at checkpoints', np.round(100*a[:,1],2),'CPU_s',round(a[-1,-1],3),flush=True)
        all_runs.append(rows)
    result = np.array(all_runs)
    print('mean top1 pct (sd across seeds), median cumulative training process CPU seconds')
    print('init step seen8 novel8 novel32 CPU_s')
    for kind,group in zip(KINDS,result.transpose(1,2,0,3)):
        for step,r in zip(SNAPS,group):
            print(kind,step,*(f'{col.mean()*100:.2f}({col.std()*100:.2f})' for col in r[:,:3].T),f'{np.median(r[:,-1]):.4f}')
    print('zero-gradient controls, exact | ranks | rank ties | tails | tail ties pct (seen8, novel8, novel32)')
    print(np.round(100*np.mean(controls,axis=0),3))

if __name__=='__main__':
    main()
