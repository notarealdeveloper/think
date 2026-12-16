"""Do untargeted softmax competitors change even if their IDs never occur?"""
from run import *

def run(name,seed,writer):
    a=tr.ROOT/name
    vocab=(a/'vocab.txt').read_text(encoding='utf8').splitlines()
    train=np.fromfile(a/'train.bin',dtype='<u2')
    d=definitions()
    missing=sorted(set(d)-set(vocab))
    vocab.extend(missing)
    if 'coffee' not in vocab: vocab.append('coffee')
    coffee=vocab.index('coffee')
    mask=train==coffee
    train[mask]=0  # <unk>
    held=np.array([vocab.index(w) for w in missing])
    counts=np.bincount(train,minlength=len(vocab))
    assert counts[coffee]==0 and not counts[held].any()
    e=initialize(vocab,'both',seed)
    q=Questions(vocab,d,seed)
    r=q.rows
    absent=np.isin(r,held)
    assert absent.sum()==len(held)
    # Restrict both kinds of questions to dictionary rows that never appear.
    keep=absent[q.i]
    q.i,q.idx,q.y=q.i[keep],q.idx[keep],q.y[keep]
    keep=absent[q.j]
    q.j,q.a=q.j[keep],q.a[keep]
    start=e.copy()
    rng=np.random.default_rng(seed)
    w=tr.initialize(rng,counts,embedding=e)
    m,v=[[np.zeros_like(p) for p in w] for _ in range(2)]
    def record(step):
        diff=(np.sign(e)!=np.sign(start))
        pos,auc=q.query(np.sign(e[r]))
        cos=np.dot(e[coffee],start[coffee])/(np.linalg.norm(e[coffee])*np.linalg.norm(start[coffee]))
        writer.writerow([name,seed,step,mask.sum(),len(held),len(q.i),len(q.j),
            int(diff[coffee].sum()),f'{cos:.6f}',f'{diff[held].mean():.8f}',
            f'{pos:.8f}',f'{auc:.8f}'])
    record(0)
    step=0
    while step<512:
        for x,y in tr.batches(rng,train):
            step+=1
            _,g=tr.net(w,x,y,rng)
            if step==1:
                # An independent classifier receives the entire gradient for absent IDs.
                _,b=tr.net(w+[e.copy()],x,y,np.random.default_rng(77))
                assert not np.any(b[0][held]) and not np.any(b[0][coffee])
                assert np.all(np.any(b[-1][held],axis=1)) and np.any(b[-1][coffee])
            adam(w,g,m,v,step)
            if step in STEPS: record(step)
            if step>=512: break
    print(name,seed,len(held),'absent, coffee flips',np.sum(np.sign(e[coffee])!=np.sign(start[coffee])),flush=True)

if __name__=='__main__':
    seed=int(sys.argv[1])
    (HERE/'raw').mkdir(exist_ok=True)
    with (HERE/'raw'/f'abs{seed}.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('book seed step masked_coffee absent positions members coffee_flips coffee_cosine flipped pos auc'.split())
        for name in BOOKS:
            run(name,seed,writer)
            f.flush()
