"""Test Sudocode definitions on the three existing prose splits."""
from race import tr, np, ct, clock, adam, HERE
from dictionary import definitions
import csv, gc, argparse
from collections import Counter

lib=ct.CDLL(str(HERE/'definition.so'))
lib.definitions.argtypes=[ct.c_void_p,ct.c_uint,ct.c_uint,ct.c_void_p,
                          ct.c_void_p,ct.c_uint,ct.c_uint64]
lib.definitions.restype=ct.c_int
modes=['random','order','both','shuffled','contains']
marks=[0,8,16,32,64,128,256,512]
flags=dict(random=0,order=1,both=3,shuffled=3,contains=2)

def project(vocab,d,mode,seed):
    ids={w:i for i,w in enumerate(vocab)}
    rows=np.empty(len(vocab),np.uint64)
    offsets=[0]
    values=[]
    if mode!='random':
        for w in vocab:
            for term in d.get(w,()):
                values.append(ids.setdefault(term,len(ids)))
            offsets.append(len(values))
    off=np.asarray(offsets,np.uint32)
    val=np.asarray(values,np.uint16)
    assert len(ids)<8192
    ok=lib.definitions(rows.ctypes.data,len(rows),len(ids),off.ctypes.data,
                       val.ctypes.data,flags[mode],seed)
    if not ok: raise ValueError('bad word record')
    if mode=='shuffled':
        idx=np.flatnonzero(np.diff(off))
        rows[idx]=np.random.default_rng(seed+992).permutation(rows[idx])
    return rows

def initialize(vocab,mode,seed):
    # Include loading and parsing the unmodified cached dictionary each time.
    d={} if mode=='random' else definitions()
    rows=project(vocab,d,mode,seed)
    x=np.unpackbits(rows.astype('<u8',copy=False).view('u1').reshape(-1,8),
                    axis=1,bitorder='little').astype('f')
    x*=.12
    x-=.06
    return x

def fit(vocab,mode,seed,train,counts,until):
    gc.collect()
    start=clock()
    e=initialize(vocab,mode,seed)
    init=clock()-start
    rng=np.random.default_rng(seed)
    w=tr.initialize(rng,counts,embedding=e)
    m,v=[[np.zeros_like(p) for p in w] for _ in range(2)]
    setup=elapsed=clock()-start
    history=[(0,elapsed,0,[p.copy() for p in w])]
    start=clock()
    step=seen=0
    while step<until:
        for x,y in tr.batches(rng,train):
            step+=1
            seen+=y.size
            _,g=tr.net(w,x,y,rng)
            adam(w,g,m,v,step)
            if step in marks or step==until:
                elapsed+=clock()-start
                history.append((step,elapsed,seen,[p.copy() for p in w]))
                start=clock()
            if step==until: break
    return init,setup,history

def check():
    # x and y contain exactly the same items in different order. Repeated
    # elements are present once in Contains. Odd counts avoid tie breakers.
    vocab=['a','b','c','x','y','z','other']
    d={'x':['a','b','c'],'y':['b','c','a'],'z':['b','b','c','a']}
    r,o,c,b=[project(vocab,d,m,9876) for m in ('random','order','contains','both')]
    assert c[3]==c[4]==c[5] and o[3]!=o[4] and b[3]!=b[4]
    assert r[6]==o[6]==c[6]==b[6]
    assert c[3]==((r[0]&r[1])|(r[1]&r[2])|(r[2]&r[0]))
    print('order, idempotent membership, majority and fallback checked',flush=True)

def run(name,seed,out,until):
    a=tr.ROOT/name
    vocab=(a/'vocab.txt').read_text(encoding='utf8').splitlines()
    train,test=[np.fromfile(a/(s+'.bin'),dtype='<u2') for s in ('train','test')]
    counts=np.bincount(train,minlength=len(vocab))
    d=definitions()
    has=np.array([w in d for w in vocab])
    defined=has[test[1:]]
    after=has[test[:-1]]
    assert defined.any() and after.any()
    print(name,seed,'matched',has.sum(),'of',len(vocab),'targets',defined.sum(),
          'of',len(test)-1,flush=True)
    offset=(seed+['austen','shake','torah'].index(name))%len(modes)
    initial=None
    for mode in modes[offset:]+modes[:offset]:
        init,setup,hist=fit(vocab,mode,seed,train,counts,until)
        if initial is None: initial=hist[0][-1]
        for u,v in zip(initial[1:],hist[0][-1][1:]): assert np.array_equal(u,v)
        assert np.array_equal(initial[0][~has],hist[0][-1][0][~has])
        print(name,seed,mode,'embedding ms',round(init/1e6,2),'fit s',
              round(hist[-1][1]/1e9,2),flush=True)
        for step,elapsed,seen,w in hist:
            loss,hit=tr.evaluate(w,test)
            out.writerow([name,seed,mode,step,seen,init,setup,elapsed,len(vocab),has.sum(),
                len(loss),defined.sum(),after.sum(),*(f'{x:.8f}' for x in
                (loss.mean(),hit.mean(),loss[defined].mean(),hit[defined].mean(),
                 loss[after].mean(),hit[after].mean()))])
        del hist

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed',type=int)
    p.add_argument('--steps',type=int,default=512)
    p.add_argument('--corpora',nargs='+',default=['austen','torah','shake'])
    a=p.parse_args()
    check()
    # Warm the math kernels on a toy vocabulary. No data-dependent fit.
    tr.check()
    folder=HERE/'raw'/'words'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/f'{a.seed}.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('book seed mode step observations embed_ns setup_ns wall_ns vocab matched n defined_n after_n bits accuracy defined_bits defined_accuracy after_bits after_accuracy'.split())
        for name in a.corpora:
            run(name,a.seed,writer,a.steps)
            f.flush()
