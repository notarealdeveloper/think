"""A small causal decoder, including its backward pass, in single-thread NumPy."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'

import argparse
from pathlib import Path
from time import process_time
import numpy as np

D, H, T, B = 64, 2, 32, 16
F, R = 2*D, D//H
SEED = 19
ROOT = Path(__file__).resolve().parent/'data'
lag = np.arange(T)[:,None]-np.arange(T)[None,:]
mask = np.where(lag<0,-np.inf,0).astype('f')


def initialize(rng, counts, *, embedding=None):
    def normal(*shape, scale):
        return rng.standard_normal(shape, dtype=np.float32)*scale
    # Give one head a local preference. Both heads can change all their offsets.
    prior = np.zeros((H,T),'f')
    prior[0] = -0.5*np.arange(T)
    freq = (counts+0.5)/(counts.sum()+len(counts)*0.5)
    return [normal(len(counts),D,scale=.06) if embedding is None else embedding,
            normal(D,3*D,scale=.06),
            prior,normal(D,D,scale=.04),
            normal(D,F,scale=.09),normal(F,D,scale=.05),
            normal(D,D,scale=D**-.5),np.log(freq).astype('f')]


def transpose(x):
    return x.swapaxes(-1,-2)


def norm(x):
    x = x - x.mean(-1,keepdims=True)
    inv = 1 / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)
    return x*inv,inv


def backward_norm(g,x,inv):
    return inv * (g-g.mean(-1,keepdims=True)-x*(g*x).mean(-1,keepdims=True))


def softmax(x):
    x -= x.max(-1,keepdims=True)
    np.exp(x,out=x)
    x /= x.sum(-1,keepdims=True)
    return x


def net(weights,ids,target=None,train_rng=None,*,valid=None,all_positions=False):
    """Optionally mask padded targets. Inference returns the last row by default."""
    embedding,qkv,bias,wo,up,down,out,offset = weights[:8]
    untied = len(weights)==9
    readout = weights[8] if untied else embedding
    b,t = ids.shape
    learning = target is not None

    def dropout(a):
        if train_rng is None:
            return 1.
        return (train_rng.random(a.shape,dtype='f') >= .12).astype('f')/.88

    x = embedding[ids.reshape(-1)]*8
    mx = dropout(x)
    x *= mx
    h,ih = norm(x)
    q,k,v = (h@qkv).reshape(b,t,3,H,R).transpose(2,0,3,1,4)
    i = 0 if learning or all_positions else t-1
    n = t-i
    q = q[:,:,i:]
    s = (q @ transpose(k))*(R**-.5)
    s += bias[:,lag[i:t,:t]] + mask[i:t,:t]
    p = softmax(s)
    u = (p@v).transpose(0,2,1,3).reshape(b*n,D)
    mu = dropout(u)
    residual = x.reshape(b,t,D)[:,i:].reshape(b*n,D) + (u@wo)*mu
    a,ia = norm(residual)
    z = a@up
    relu = np.maximum(z,0)
    mf = dropout(relu)
    f = relu*mf
    y,iy = norm(residual + f@down)
    rep = y@out
    logits = rep@readout.T
    logits += offset
    prob = softmax(logits)
    if not learning:
        return prob

    rows = np.arange(b*t)
    labels = target.reshape(-1)
    logloss = -np.log(prob[rows,labels])
    loss = logloss.mean() if valid is None else logloss[valid.reshape(-1)].mean()
    g = prob
    g[rows,labels] -= 1
    if valid is None:
        g /= b*t
    else:
        g *= valid.reshape(-1,1)
        g /= valid.sum()
    doffset = g.sum(0)
    dread = g.T@rep
    dembed = np.zeros_like(embedding) if untied else dread
    dr = g@readout
    dout = y.T@dr
    dy = backward_norm(dr@out.T,y,iy)
    ddown = f.T@dy
    dz = (dy@down.T)*mf*(z>0)
    dup = a.T@dz
    du = dy + backward_norm(dz@up.T,a,ia)
    dwo = u.T@(du*mu)
    dc = ((du*mu)@wo.T).reshape(b,t,H,R).transpose(0,2,1,3)
    dv = transpose(p)@dc
    dp = dc@transpose(v)
    ds = p*(dp-(p*dp).sum(-1,keepdims=True))
    dbias = np.zeros_like(bias)
    for head,db in enumerate(ds.sum(0)):
        np.add.at(dbias[head],lag[:t,:t],db)
    ds *= R**-.5
    dq,dk = ds@k,transpose(ds)@q
    joined = np.stack([dq,dk,dv],axis=2).transpose(0,3,2,1,4).reshape(b*t,3*D)
    dqkv = h.T@joined
    dx = du + backward_norm(joined@qkv.T,h,ih)
    np.add.at(dembed,ids.reshape(-1),dx*mx*8)
    return loss, [dembed,dqkv,dbias,dwo,dup,ddown,dout,doffset] + ([dread] if untied else [])


def check():
    rng = np.random.default_rng(27)
    w = [v.astype('d') for v in initialize(rng, np.ones(21))]
    src = rng.integers(21,size=(3,8))
    x,t = src[:,:-1],src[:,1:]
    loss,g = net(w,x,t)
    p = np.stack([net(w,x[:,:i+1]) for i in range(x.shape[1])],axis=1)
    np.testing.assert_allclose(p.sum(axis=-1),1)
    np.testing.assert_allclose(-np.log(np.take_along_axis(p,t[...,None],axis=2)).mean(),loss,rtol=1e-10)
    for v,d in zip(w,g):
        idx = np.unravel_index(abs(d).argmax(),d.shape)
        eps = 1e-6
        orig = v[idx]
        v[idx] = orig+eps
        hi = net(w,x,t)[0]
        v[idx] = orig-eps
        lo = net(w,x,t)[0]
        v[idx] = orig
        np.testing.assert_allclose((hi-lo)/(2*eps),d[idx],rtol=1e-5,atol=1e-7)
    for length in (T+2,2*T,B*T+7):
        ids = np.arange(length)
        pairs = list(batches(rng,ids))
        np.testing.assert_array_equal(np.sort(np.concatenate([x.ravel() for x,_ in pairs])),ids[:-1])
        for x,y in pairs:
            np.testing.assert_array_equal(x+1,y)
        stream = rng.integers(21,size=length)
        bits,hit = evaluate(w,stream)
        for i in (1,T,T+1,length-1):
            row = net(w,stream[None,max(0,i-T):i])[0]
            np.testing.assert_allclose(bits[i-1],-np.log2(row[stream[i]]))
            assert hit[i-1] == (row.argmax()==stream[i])
    print('causality, probability mass and finite differences passed')


def evaluate(w,stream,distributions=None):
    """The prediction at i has exactly min(i,T) previous tokens, no wrapping."""
    bits = np.empty(len(stream)-1)
    hit = np.empty(len(bits),dtype=bool)
    def score(i,x):
        p = net(w,x)
        if distributions is not None:
            distributions[i-1:i-1+len(x)] = p
        y = stream[i:i+len(x)]
        bits[i-1:i-1+len(x)] = -np.log2(p[np.arange(len(y)),y])
        hit[i-1:i-1+len(x)] = p.argmax(1)==y
    for i in range(1,min(T,len(stream))):
        score(i,stream[None,:i])
    if len(stream)>T:
        windows = np.lib.stride_tricks.sliding_window_view(stream[:-1], T)
        for start in range(0,len(windows),256):
            score(T+start,windows[start:start+256])
    assert np.isfinite(bits).all()
    return bits,hit


def batches(rng,stream):
    # Every transition exactly once per epoch, independently shifted chunk starts.
    size = len(stream)-1
    offset = rng.integers(T)
    if offset:
        yield stream[None,:offset],stream[None,1:offset+1]
    end = offset+(size-offset)//T*T
    if end>offset:
        chunks = np.lib.stride_tricks.sliding_window_view(stream[offset:end+1], T+1)[::T]
        idx = rng.permutation(len(chunks))
        for start in range(0,len(chunks),B):
            seq = chunks[idx[start:start+B]]
            yield seq[:,:-1],seq[:,1:]
    if end<size:
        yield stream[None,end:-1],stream[None,end+1:]


def describe(bits,hit):
    return f'n={len(bits)} bits={bits.mean():.6f} ppl={2**bits.mean():.3f} hit={hit.mean()*100:.3f}%'


def run(name,epochs,seed,save_prob=False):
    folder = ROOT/name
    V = len((folder/'vocab.txt').read_text().splitlines())
    train,valid,test = [np.fromfile(folder/(s+'.bin'),dtype='<u2') for s in ('train','valid','test')]
    assert all(a.max()<V and len(a)>T for a in (train,valid,test))
    print(f'\n{name} seed={seed} V={V} tokens={len(train)}/{len(valid)}/{len(test)}')
    start = process_time()
    rng = np.random.default_rng(seed)
    w = initialize(rng,np.bincount(train,minlength=V))
    m,v = [[np.zeros_like(p) for p in w] for _ in range(2)]
    print('parameters',sum(p.size for p in w),'bytes',sum(p.nbytes for p in w))
    step, best, best_loss, fit_s, val_s = 0, 0, np.inf, process_time()-start, 0
    for epoch in range(1,epochs+1):
        start = process_time()
        losses, n = 0.,0
        for x,y in batches(rng,train):
            step += 1
            loss,grads = net(w,x,y,rng)
            n += y.size
            losses += float(loss)*y.size
            lr = .004 * min(step/60,1.,(600/step)**.5)
            scale = min(1.,1/(sum(float((g*g).sum()) for g in grads)**.5+1e-8))
            for p,g,a,b in zip(w,grads,m,v):
                g *= scale
                a *= .9
                a += .1*g
                b *= .99
                b += .01*g*g
                p -= (lr/(1-.9**step))*a / (np.sqrt(b/(1-.99**step))+1e-8)
        assert n==len(train)-1
        fit_s += process_time()-start
        start = process_time()
        bits,hit = evaluate(w,valid)
        if bits.mean()<best_loss:
            best,best_loss = epoch,bits.mean()
            snapshot = [p.copy() for p in w]
            vb,vh,best_s = bits,hit,fit_s
        val_s += process_time()-start
        print(f'{epoch:2d} train_bits={losses/n/np.log(2):.4f} valid {describe(bits,hit)} fit_s={fit_s:.3f}',flush=True)
        if epoch-best >= 2:
            break
    start = process_time()
    bits,hit = evaluate(snapshot,test)
    test_s = process_time()-start
    print(f'best={best} best_fit_s={best_s:.3f} total_fit_s={fit_s:.3f} val_s={val_s:.3f} test_s={test_s:.3f}')
    print(f'test {describe(bits,hit)}')
    if save_prob:
        for split,stream,b,h in [('valid',valid,vb,vh),('test',test,bits,hit)]:
            prob = np.empty((len(stream)-1,V),dtype=np.float32)
            check_b,check_h = evaluate(snapshot,stream,prob)
            np.testing.assert_array_equal(check_b,b)
            np.testing.assert_array_equal(check_h,h)
            assert (prob>=0).all()
            np.testing.assert_allclose(prob.sum(axis=1),1.,atol=1e-6)
            np.save(folder/('transformer_'+split+'.npy'),prob)
            del prob
    np.savez(folder/'transformer.npz',bits=bits,hit=hit,valid_bits=vb,valid_hit=vh)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='*')
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--save-prob',action='store_true',
                        help='also save full validation and test distributions (.npy)')
    args = parser.parse_args()
    check()
    for name in args.names:
        run(name,args.epochs,args.seed,args.save_prob)
