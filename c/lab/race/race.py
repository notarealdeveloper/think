"""Paired, initialization-inclusive wall-time comparison on real chord changes."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'seq'))
import transformer as tr   # sets single-thread BLAS before importing NumPy
import numpy as np
import csv, ctypes as ct, gc, itertools, time, argparse, os
import music

MODES = ('random','think','shuffled','keys','gaussian')
T,B = tr.T,tr.B
STEPS = [0,1,2,4,8,12,16,20,24,30,36,45,60,75,90,105,120,150,180,
         210,240,270,300,360,420,480,540,600,720,840,960]
clock = time.perf_counter_ns
lib = ct.CDLL(str(HERE/'encode.so'))
lib.encode.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_uint64]
lib.encode.restype = ct.c_int

def dataset():
    pieces = music.fetch()
    songs = {k:[[tuple(f) for f,_ in itertools.groupby(s)] for s in group]
             for k,group in pieces.items()}
    # Keep IDs fixed across runs. Only the first n rows take part in training.
    train = {c for s in songs['train'] for c in s}
    extra = {c for ss in songs.values() for s in ss for c in s} - train
    words = sorted(train)+sorted(extra)
    ids = {w:i for i,w in enumerate(words)}
    songs = {k:[np.array([ids[c] for c in s],np.int32) for s in ss]
             for k,ss in songs.items()}
    assert all(len(s)>=2 and (s[1:]!=s[:-1]).all() for ss in songs.values() for s in ss)
    counts = np.bincount(np.concatenate(songs['train']),minlength=len(words))
    n = len(train)
    assert n==2420 and len(words)==3141 and (counts[:n]>0).all() and not counts[n:].any()
    return songs,words,counts,n

def bits(words,mode,seed):
    # Include marshalling from the pitches of each type, not the entire stream.
    packed = np.empty(len(words),np.uint64)
    m = {'random':0,'think':1,'shuffled':1,'keys':2}[mode]
    pitches = (np.array([a+(0,)*(4-len(a)) for a in words],dtype=np.uint8)
               if m else None)
    if not lib.encode(packed.ctypes.data, pitches.ctypes.data if m else None,
                      len(words),m,seed):
        raise ValueError('unexpected record')
    return packed

def embed(words,n,mode,seed):
    if mode=='gaussian':
        return np.random.default_rng(seed+10000).standard_normal((len(words),64),dtype='f')*.06
    packed = bits(words,mode,seed)
    if mode=='shuffled':
        rng = np.random.default_rng(seed+10000)
        rng.shuffle(packed[:n])
        rng.shuffle(packed[n:])
    signs = np.unpackbits(packed.astype('<u8',copy=False).view('u1').reshape(-1,8),
                          axis=1,bitorder='little').astype('f')
    signs *= .12
    signs -= .06
    return signs

def blocks(songs):
    chunks = [s[i:i+T+1] for s in songs for i in range(0,len(s)-1,T)]
    x = np.zeros((len(chunks),T+1),np.int32)
    valid = np.zeros((len(chunks),T),bool)
    for i,chunk in enumerate(chunks):
        x[i,:len(chunk)] = chunk
        valid[i,:len(chunk)-1] = True
    assert valid.sum()==sum(len(s)-1 for s in songs)
    return x,valid

def adam(w,grad,m,v,step):
    lr = .004 * min(step/60,1.,(600/step)**.5)
    scale = min(1.,1/(sum(float((g*g).sum()) for g in grad)**.5+1e-8))
    for p,g,a,b in zip(w,grad,m,v):
        g *= scale
        a *= .9
        a += .1*g
        b *= .99
        b += .01*g*g
        p -= (lr/(1-.9**step))*a / (np.sqrt(b/(1-.99**step))+1e-8)

def fit(train,words,counts,n,mode,seed,until,link="tied"):
    # Time all model-specific work, including object encoding and casting.
    gc.collect()
    start = clock()
    embedding = embed(words,n,mode,seed)
    done = clock()
    rng = np.random.default_rng(seed)
    full = tr.initialize(rng,counts,embedding=embedding)
    if link=='input':
        full.append(embed(words,n,'random',seed+40000))
    w = list(full)
    for j in (0,7,8) if link=='input' else (0,7):
        w[j] = full[j][:n]
    m,v = [[np.zeros_like(p) for p in w] for _ in range(2)]
    x,valid = train
    setup = clock()-start
    used,step,obs = setup,0,0
    history = [(0,used,0,[p.copy() for p in full])]
    start_step = clock()
    while step<until:
        order = rng.permutation(len(x))
        for i in range(0,len(x),B):
            batch = order[i:i+B]
            a,keep = x[batch],valid[batch]
            step += 1
            obs += int(keep.sum())
            _,g = tr.net(w,a[:,:-1],a[:,1:],rng,valid=keep)
            if link=='frozen':
                g[0].fill(0)
            adam(w,g,m,v,step)
            if step in STEPS or step==until:
                used += clock()-start_step
                history.append((step,used,obs,[p.copy() for p in full]))
                start_step = clock()
            if step>=until: break
    assert np.array_equal(full[0][n:],history[0][3][0][n:])
    for j in range(7,len(full)):
        assert np.array_equal(full[j][n:],history[0][3][j][n:])
    if link=='frozen': assert np.array_equal(full[0],history[0][3][0])
    assert np.isfinite(full[0]).all()
    return (done-start,setup),history

def queries(ss):
    # Exactly min(32, prefix length) real preceding chords for every target.
    # First 32 transitions in a piece are evaluated in one triangular pass.
    early,mask = blocks([s[:T+1] for s in ss])
    late = [np.lib.stride_tricks.sliding_window_view(s,T+1)[1:]
            for s in ss if len(s)>T+1]
    late = np.concatenate(late) if late else np.empty((0,T+1),int)
    y = np.concatenate([early[:,1:][mask],late[:,-1]])
    idx = np.concatenate([np.repeat(np.arange(len(ss)),mask.sum(1)),
                            np.repeat(np.arange(len(ss)),[max(0,len(s)-1-T) for s in ss])])
    assert len(y)==sum(len(s)-1 for s in ss)
    return early,mask,late,y,idx

def evaluate(w,q,n):
    early,mask,late,y,_ = q
    bits,hit,rank5 = np.empty(len(y)),np.empty(len(y),bool),np.empty(len(y),bool)
    offset = 0
    def add(p):
        nonlocal offset
        j = slice(offset,offset+len(p))
        true = p[np.arange(len(p)),y[j]]
        bits[j] = -np.log2(true)
        hit[j] = p.argmax(1)==y[j]
        rank5[j] = (p>true[:,None]).sum(1)<5
        offset += len(p)
    for i in range(0,len(early),16):
        p = tr.net(w,early[i:i+16,:-1],all_positions=True)
        add(p[mask[i:i+16].ravel()])
    for i in range(0,len(late),256):
        add(tr.net(w,late[i:i+256,:-1]))
    assert offset==len(y) and np.isfinite(bits).all()
    return bits,hit,rank5

def check(ds):
    songs,words,counts,n = ds
    for mode in ['random','think','keys']:
        assert len(set(bits(words,mode,100)))==len(words)
    # Compare the new mask and all-position path to the original implementation.
    rng = np.random.default_rng(37)
    w = tr.initialize(rng,np.ones(40))
    s = rng.integers(40,size=(5,13))
    a,g = tr.net(w,s[:,:-1],s[:,1:])
    p = np.pad(s,((0,0),(0,T+1-s.shape[1])))
    b,h = tr.net(w,p[:,:-1],p[:,1:],valid=np.arange(T)[None,:].repeat(5,0)<12)
    np.testing.assert_allclose(a,b,rtol=1e-6)
    for l,r in zip(g,h): np.testing.assert_allclose(l,r,atol=5e-7)
    # Splitting an initially identical readout divides the shared gradient.
    value,sep = tr.net(w+[w[0].copy()],s[:,:-1],s[:,1:])
    np.testing.assert_allclose(value,a)
    np.testing.assert_allclose(sep[0]+sep[-1],g[0],atol=1e-7)
    for u,v in zip(sep[1:8],g[1:]): np.testing.assert_allclose(u,v)
    ss = [rng.integers(40,size=i) for i in (4,15,33,47,72)]
    q = queries(ss)
    got = evaluate(w,q,40)
    for i,s in enumerate(ss):
        ref = tr.evaluate(w,s)
        for u,v in zip(got[:2],ref):
            np.testing.assert_allclose(u[q[-1]==i],v,atol=4e-6)
    print('encoding, padding, gradients, scores and piece boundaries checked',flush=True)

def run(seed,until,methods,dest,link):
    ds = dataset()
    songs,words,counts,n = ds
    train = blocks(songs['train'])
    # Exclude two validation pieces with long overlaps identified in the audit.
    held = {'valid':[s for i,s in enumerate(songs['valid']) if i not in (33,51)],
            'test':songs['test']}
    splits = {k:queries(ss) for k,ss in held.items()}
    check(ds)
    # One shared warm-up for library dispatch and page allocation.
    fit(train,words,counts,n,'random',999,3)
    fit(train,words,counts,n,'think',999,3)
    dest.mkdir(exist_ok=True)
    order = list(methods)
    order = order[seed%len(order):]+order[:seed%len(order)]
    with (dest/f'{seed}.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','mode','step','observations','embed_ns','setup_ns',
                         'wall_ns','split','n','new_n','bits','accuracy','top5',
                         'seen_bits','new_bits','seen_accuracy','new_accuracy'])
        initial = None
        for mode in order:
            (embed_ns,setup),hist = fit(train,words,counts,n,mode,seed,until,link)
            if initial is None: initial=hist[0][-1][1:]
            for a,b in zip(initial,hist[0][-1][1:]): assert np.array_equal(a,b)
            print(seed,mode,'init_ms',round(embed_ns/1e6,3),'fit_s',round(hist[-1][1]/1e9,3),flush=True)
            for step,t,obs,w in hist:
                for split,q in splits.items():
                    novel = q[3]>=n
                    loss,hit,five = evaluate(w,q,n)
                    writer.writerow([seed,mode,step,obs,embed_ns,setup,t,split,len(loss),novel.sum(),
                              *(f'{v:.8f}' for v in (loss.mean(),hit.mean(),five.mean(),
                              loss[~novel].mean(),loss[novel].mean(),hit[~novel].mean(),hit[novel].mean()))])
                    if split=='test' and step in (0,30,90,180,300,600,960):
                        print(step,round(loss.mean(),3),round(100*hit.mean(),2),flush=True)
            f.flush()
            del hist

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('seed',type=int,nargs='?',default=20)
    ap.add_argument('--steps',type=int,default=960)
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    ap.add_argument('--out',type=Path,default=HERE/'raw')
    ap.add_argument('--link',choices=['tied','input','frozen'],default='tied')
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    if a.check:
        tr.check()
        check(dataset())
    else:
        run(a.seed,a.steps,a.modes,a.out,a.link)
