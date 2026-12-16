"""Keep the classifier distinct from the rows used to read defined words."""
from run import *

def evaluate_alignment(q,x,target):
    # Fit each inverse only on OTHER headwords. Ridge strength fixed a priori.
    folds=np.random.default_rng(2442).permutation(len(x))%5
    z=np.zeros_like(x,dtype='d')
    for fold in range(5):
        train=folds!=fold
        a=x[train].astype('d')
        b=target[train].astype('d')
        avg=a.mean(0)
        a-=avg
        base=b.mean(0)
        b-=base
        cov=a.T@a
        reg=.1*np.trace(cov)/len(cov)
        P=np.linalg.solve(cov+reg*np.eye(len(cov)),a.T@b)
        z[~train]=(x[~train]-avg)@P+base
    return q.query(np.sign(z))

def run_separate(name,seed,mode):
    a=tr.ROOT/name
    vocab=(a/'vocab.txt').read_text(encoding='utf8').splitlines()
    train,test=[np.fromfile(a/(s+'.bin'),dtype='<u2') for s in ('train','test')]
    counts=np.bincount(train,minlength=len(vocab))
    e=initialize(vocab,'both',seed)
    q=Questions(vocab,definitions(),seed)
    r=q.rows
    src0=e[r].copy()
    rng=np.random.default_rng(seed)
    w=tr.initialize(rng,counts,embedding=e)
    tied=w[0]
    # Only the defined words get distinct input rows. The other rows
    # are still tied. A copy of their input vectors can be reconstructed
    # at each step from the materialized output table.
    separate=mode!='replay'
    if separate: w.append(src0.copy())
    m,v=[[np.zeros_like(p) for p in w] for _ in range(2)]
    step=0
    def views():
        if not separate: return w
        x=tied.copy()
        x[r]=w[-1]
        return [x]+w[1:8]+[tied]
    while step<512:
        for src,y in tr.batches(rng,train):
            step+=1
            table=views()
            _,g=tr.net(table,src,y,rng)
            if separate:
                # Sum the two gradient paths for all still-tied rows.
                subset=g[0][r].copy()
                g[0][r]=0
                g[0]+=g[8]
                g[8]=subset
                if mode=='stable': g[8].fill(0)
            adam(w,g,m,v,step)
            if step==512: break
    table=views()
    loss,hit=tr.evaluate(table,test)
    z,output=table[0][r],tied[r]
    if mode=='stable': np.testing.assert_array_equal(z,src0)
    p,m=q.query(np.sign(z))
    op,om=q.query(np.sign(output))
    rp,rm=evaluate_alignment(q,z,src0)
    zero=np.sign(src0)
    # An information-free reference from the same trained rows, randomly
    # paired to the questions. This only diagnoses the readout.
    shuf=np.random.default_rng(seed+26).permutation(z)
    sp,sm=q.query(np.sign(shuf))
    covered=np.isin(test[1:],r)
    after=np.isin(test[:-1],r)
    print(name,seed,mode,'ppl %.2f, in %.3f out %.3f ridge %.3f'%(2**loss.mean(),p,op,rp),flush=True)
    return [name,seed,mode,*(f'{num:.9f}' for num in [loss.mean(),hit.mean(),loss[covered].mean(),
        loss[after].mean(),p,m,op,om,np.mean(np.sign(z)!=zero),np.mean(np.sign(output)!=zero),rp,rm,sp,sm])]

def gradient_check():
    rng=np.random.default_rng(3)
    w=tr.initialize(rng,np.ones(11))
    seq=rng.integers(0,11,size=(5,9))
    x=seq[:,:-1]
    y=seq[:,1:]
    v,a=tr.net(w,x,y)
    v2,b=tr.net(w+[w[0].copy()],x,y)
    np.testing.assert_allclose(v,v2)
    np.testing.assert_allclose(a[0],b[0]+b[8],atol=2e-7)
    for u,j in zip(a[1:],b[1:8]): np.testing.assert_allclose(u,j)
    print('independent input and output gradients reconstruct tied gradient',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('seed',type=int)
    ap.add_argument('--books',nargs='+',default=BOOKS,choices=BOOKS)
    ap.add_argument('--modes',nargs='+',default=['stable','twins','replay'],choices=['stable','twins','replay'])
    a=ap.parse_args()
    gradient_check()
    path=HERE/'raw'/f'sep{a.seed}.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('book seed mode bits accuracy defined_bits after_bits pos auc out_pos out_auc in_flips out_flips ridge_pos ridge_auc shuffled_pos shuffled_auc'.split())
        for book in a.books:
            for mode in a.modes:
                writer.writerow(run_separate(book,a.seed,mode))
                f.flush()
