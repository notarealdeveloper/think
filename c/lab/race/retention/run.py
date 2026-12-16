"""Can a word still answer its own questions after next-token training?"""
import csv, argparse, sys, gc
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from words import project, initialize, definitions, tr, np, adam, clock
from readback import signs

MODES=['free','sign','fixed','joint']
BOOKS=['austen','torah','shake']
STEPS=(0,32,128,256,512)

class Questions:
    def __init__(self,vocab,d,seed):
        # Reconstruct exactly the symbol IDs allocated in words.project.
        symbols=dict(zip(vocab,range(len(vocab))))
        for w in vocab:
            for t in d.get(w,[]): symbols.setdefault(t,len(symbols))
        terms=sorted({t for v in d.values() for t in v})
        for t in terms: symbols.setdefault(t,len(symbols))
        ids={t:i for i,t in enumerate(terms)}
        self.base=signs(project(list(symbols),{},'random',seed))[[symbols[t] for t in terms]]
        self.rows=np.array([i for i,w in enumerate(vocab) if w in d])
        member=[]
        pos=[]
        neg=[]
        for j,i in enumerate(self.rows):
            w=vocab[i]
            cols={ids[t] for t in d[w]}
            bad=cols|({ids[w]} if w in ids else set())
            neg.append(np.array([c for c in range(len(terms)) if c not in bad]))
            member.extend((j,c) for c in sorted(cols) if terms[c]!=w)
            pos.extend((j,k,ids[t]) for k,t in enumerate(d[w]))
        self.i,slot,self.y=np.array(pos).T
        self.idx=(np.arange(64)+17*slot[:,None]+1)%64
        self.j,self.a=np.array(member).T
        self.neg=neg
        self.pool=np.zeros((len(neg),len(terms)),int)
        self.size=np.array([len(n) for n in neg])
        for j,n in enumerate(neg): self.pool[j,:len(n)]=n
        self.terms=terms

    def query(self,x):
        # x = rows for the covered headwords, in dictionary intersection order.
        score=x[self.i[:,None],self.idx] @ self.base.T
        win=score==score.max(1,keepdims=True)
        hit=win[np.arange(len(self.i)),self.y]/win.sum(1)
        sim=x@self.base.T
        byrow=[np.sort(sim[j,n]) for j,n in enumerate(self.neg)]
        auc=[]
        for j,a in zip(self.j,self.a):
            r=byrow[j]
            lo=r.searchsorted(sim[j,a])
            hi=r.searchsorted(sim[j,a],side='right')
            auc.append((lo+hi)*.5/len(r))
        return hit.mean(),np.mean(auc)

    def sample(self,rng,k=64):
        slot=rng.integers(len(self.i),size=k)
        mem=rng.integers(len(self.j),size=k)
        j=self.j[mem]
        b=self.pool[j,rng.integers(self.size[j])]
        return slot,mem,b

    def auxiliary(self,x,sample):
        # Two fixed, parameter-free readouts. Gradients apply to x only.
        slot,mem,b=sample
        k=len(slot)
        i,idx,y=self.i[slot],self.idx[slot],self.y[slot]
        z=x[i[:,None],idx]@self.base.T*4
        p=tr.softmax(z)
        loss=-np.log(p[np.arange(k),y]).mean()
        p[np.arange(k),y]-=1
        g=np.zeros_like(x)
        np.add.at(g,(i[:,None],idx),(p@self.base)*(4./k))
        j=self.j[mem]
        diff=self.base[self.a[mem]]-self.base[b]
        z=-2*(x[j]*diff).sum(1)
        loss+=np.logaddexp(0,z).mean()
        np.add.at(g,j,(-2./k)*diff*np.exp(-np.logaddexp(0,-z))[:,None])
        return loss,g

def check(vocab,seed):
    d=definitions()
    q=Questions(vocab,d,seed)
    assert len(q.base)==578
    expected=initialize(vocab,'both',seed)[q.rows]
    rng=np.random.default_rng(seed)
    # Independently reconstruct every projected row from the question keys.
    votes=np.zeros_like(expected)
    np.add.at(votes,(q.i[:,None],q.idx),q.base[q.y])
    for i,t in enumerate(q.rows):
        for w in set(d[vocab[t]]): votes[i]+=q.base[q.terms.index(w)]
    fallback=initialize(vocab,'random',seed)[q.rows]
    np.testing.assert_array_equal(expected,np.where(votes==0,fallback,.06*np.sign(votes)))
    x=expected.astype('d')
    s=q.sample(rng)
    _,g=q.auxiliary(x,s)
    for ix in np.argsort(-abs(g).ravel())[:4]:
        ij=np.unravel_index(ix,g.shape)
        dx=np.zeros_like(x)
        dx[ij]=1.e-6
        fd=(q.auxiliary(x+dx,s)[0]-q.auxiliary(x-dx,s)[0])/2e-6
        np.testing.assert_allclose(fd,g[ij],rtol=1.e-5,atol=1.e-7)
    print(len(q.rows),'rows,',len(q.i),'slots,',len(q.j),'members, codebook and auxiliary gradients checked')

def fit(vocab,stream,counts,mode,seed,until):
    gc.collect()
    start=clock()
    e=initialize(vocab,'both',seed)
    rng=np.random.default_rng(seed)
    extra=np.random.default_rng(81000+seed)
    w=tr.initialize(rng,counts,embedding=e)
    m,v=[[np.zeros_like(p) for p in w] for _ in range(2)]
    q=Questions(vocab,definitions(),seed)
    rows=q.rows
    polarity=np.sign(e[rows])
    spent=clock()-start
    step=0
    hist=[(0,spent,[p.copy() for p in w])]
    start=clock()
    while step<until:
        for src,y in tr.batches(rng,stream):
            step+=1
            _,g=tr.net(w,src,y,rng)
            if mode=='fixed': g[0][rows]=0
            elif mode=='joint':
                _,aux=q.auxiliary(e[rows],q.sample(extra))
                g[0][rows]+=.02*aux
            adam(w,g,m,v,step)
            if mode=='sign':
                e[rows]=polarity*np.maximum(polarity*e[rows],.001)
            if step in STEPS or step==until:
                spent+=clock()-start
                hist.append((step,spent,[p.copy() for p in w]))
                start=clock()
            if step==until: break
    if mode in ('fixed','sign'): np.testing.assert_array_equal(polarity,np.sign(e[rows]))
    if mode=='fixed': np.testing.assert_array_equal(hist[0][2][0][rows],e[rows])
    return q,hist

def run(name,seed,modes,until,writer):
    a=tr.ROOT/name
    vocab=(a/'vocab.txt').read_text(encoding='utf8').splitlines()
    train,test=[np.fromfile(a/(s+'.bin'),dtype='<u2') for s in ('train','test')]
    counts=np.bincount(train,minlength=len(vocab))
    check(vocab,seed)
    shift=(seed+BOOKS.index(name))%len(modes)
    for mode in modes[shift:]+modes[:shift]:
        q,hist=fit(vocab,train,counts,mode,seed,until)
        r=q.rows
        before=hist[0][-1][0][r]
        covered=np.isin(test[1:],r)
        for step,elapsed,w in hist:
            e=w[0][r]
            bit=np.sign(e)
            p,m=q.query(bit)
            fp,fm=q.query(e.astype('d'))
            flips=np.mean(bit!=np.sign(before),axis=1)
            cos=(e*before).sum(1)/(np.linalg.norm(e,axis=1)*np.linalg.norm(before,axis=1))
            # The earlier run provides a reproducibility check on the free arm.
            loss,hit=tr.evaluate(w,test)
            writer.writerow([name,seed,mode,step,elapsed,len(r),len(q.i),len(q.j),len(loss),
               *(f'{val:.9f}' for val in [loss.mean(),hit.mean(),loss[covered].mean(),p,m,fp,fm,
               flips.mean(),cos.mean(),flips[counts[r]<10].mean(),flips[counts[r]>=100].mean()])])
            if step in (0,until):
                print(name,seed,mode,step,'ppl %.2f pos %.3f auc %.3f flips %.3f'%(2**loss.mean(),p,m,flips.mean()),flush=True)
        del hist

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('seed',type=int)
    ap.add_argument('--steps',type=int,default=512)
    ap.add_argument('--books',nargs='+',default=BOOKS,choices=BOOKS)
    ap.add_argument('--modes',nargs='+',default=MODES,choices=MODES)
    ap.add_argument('--out',type=Path,default=HERE/'raw')
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/f'{a.seed}.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('book seed mode step fit_ns heads positions members targets bits accuracy defined_bits pos auc float_pos float_auc flipped cosine rare_flips frequent_flips'.split())
        for book in a.books:
            run(book,a.seed,a.modes,a.steps,writer)
            f.flush()
