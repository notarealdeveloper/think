"""All retrieval and similarity on binary codes use XOR/popcount only.
Statistics and exact sparse controls are computed separately in Python.
"""
from build import HERE,ids,sparse,np,similarity,json
from audit import categories,animals,simlex,toefl
from scipy.stats import rankdata,spearmanr
import csv
import math
import argparse

def rho(x,y):
    return float(spearmanr(x,y).statistic) if np.ptp(x) and np.ptp(y) else 0.

def auc(s,y):
    p=y.sum()
    if p==0 or p==len(y): return np.nan
    return (rankdata(s)[y].sum()-p*(p+1)/2)/(p*(len(y)-p))

def classmeasures(m,labels,ok):
    aa=[]
    near=[]
    for i,score in enumerate(m):
        y=(labels[ok[i]]==labels[i])
        v=score[ok[i]]
        if y.any() and not y.all():
            aa.append(auc(v,y))
            near.append(y[v==max(v)].mean())
    return np.array([np.mean(aa),np.mean(near),len(aa)])

def transfer(m,y):
    # For every positive i and negative j keep both out of both prototypes.
    # How often is i closer to the remaining positives vs negatives than j?
    z=[]
    for attr in y.T:
        p,n=np.where(attr)[0],np.where(~attr)[0]
        if min(len(p),len(n))<4: continue
        pp=m[np.ix_(p,p)]; nn=m[np.ix_(n,n)]; pn=m[np.ix_(p,n)]
        u=(pp.sum(1)-pp.diagonal())[:,None]-(pn.sum(0)-pn)
        v=(pn.sum(1)[:,None]-pn)-(nn.sum(1)-nn.diagonal())
        diff=u*(len(n)-1)-v*(len(p)-1)
        z.append(np.mean((diff>1e-10)+.5*(abs(diff)<1e-10)))
    return np.mean(z),len(z)

def normalized(a):
    norm=np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel())
    return sparse.diags(1/np.maximum(norm,1e-15))@a

class Tests:
    def __init__(self,folder):
        nd,names=json.loads((folder/'names.json').read_text())
        vocab=set(names[:nd])
        self.sim=[(x,y,score) for x,y,_,score in simlex() if x in vocab and y in vocab]
        self.toe=[q for q in toefl() if all(w in vocab for w in q)]
        self.cats={w:c for w,c in categories().items() if w in vocab}
        animals_,attrs,traits=animals()
        self.ani=[w for w in animals_ if w in vocab]
        self.y=traits[[animals_.index(w) for w in self.ani]].astype(bool)
        self.labels=np.array(list(self.cats.values()))
        used=set(self.cats)|set(self.ani)
        for x,y,s in self.sim: used.update([x,y])
        for q in self.toe: used.update(q)
        self.words=sorted(used)
        wid={v:i for i,v in enumerate(names)}
        ix={v:i for i,v in enumerate(self.words)}
        self.sel=ids([wid[x] for x in self.words])
        self.bx=ids([ix[x] for x in self.cats])
        self.ax=ids([ix[x] for x in self.ani])
        self.tx=ids([[ix[x] for x in t] for t in self.toe])
        self.sx=ids([[ix[x],ix[y]] for x,y,_ in self.sim])
        self.human=np.array([s for x,y,s in self.sim])
        self.a=sparse.load_npz(folder/'links.npz').astype('float64')
        self.g=g=self.a.maximum(self.a.T).tocsr()
        # Hard pairs have no edge and not a single shared content neighbor
        # in either direction. Only three- and four-step walks can link them
        # in the two-round representations.
        local=g[self.sel]
        close=((local@local.T)+local[:,self.sel]).toarray()>0
        np.fill_diagonal(close,True)
        self.far=~close
        self.hard=self.far[np.ix_(self.bx,self.bx)]
        self.keep=self.far[tuple(self.sx.T)]
        self.all=~np.eye(len(self.cats),dtype=bool)
        self.ii=np.triu_indices(len(self.ani),k=1)
        self.animal_target=-(self.y[:,None,:]!=self.y[None,:,:]).sum(axis=2)[self.ii]
        self.folder=folder

    def exact(self):
        for name,a in [('bag_cos',self.a),('graph_cos',self.g)]:
            x=normalized(a[self.sel])
            yield name,(x@x.T).toarray()
        deg=np.diff(self.g.indptr)
        k=np.floor(np.sqrt(deg)/2)
        k[deg==0]=1
        g=normalized(self.g+sparse.diags(k)).tocsr()
        x=normalized(g[self.sel]@g)
        yield 'graph2_cos',(x@x.T).toarray()

    def binary(self,name,width=512):
        packed=np.load(self.folder/(name+'.npy'),mmap_mode='r')
        reduced=np.ascontiguousarray(packed[self.sel,:width])
        n=len(reduced)
        a,b=np.triu_indices(n,k=1)
        v=similarity(reduced,a,b)/(64.*width)
        m=np.eye(n)
        m[a,b]=m[b,a]=v
        return m

    def score(self,m):
        sc=m[tuple(self.sx.T)]
        r=m[self.tx[:,0,None],self.tx[:,1:]]
        wins=r==r.max(1)[:,None]
        bl=m[np.ix_(self.bx,self.bx)]
        ac=m[np.ix_(self.ax,self.ax)]
        return dict(toefl=(wins[:,0]/wins.sum(1)).sum(),sim=rho(sc,self.human),
            far_sim=rho(sc[self.keep],self.human[self.keep]),
            **dict(zip(('class_auc','nearest','anchors'),classmeasures(bl,self.labels,self.all))),
            **dict(zip(('far_auc','far_nearest','far_anchors'),classmeasures(bl,self.labels,self.hard))),
            traits_rho=rho(ac[self.ii],self.animal_target),traits_auc=transfer(ac,self.y)[0])

def main():
    results=[]
    for seed,scrub in [(19,False),(19,True),(20,True),(21,True)]:
        folder=HERE/'data'/f'webster-{seed}{"-scrub" if scrub else ""}'
        t=Tests(folder)
        print(seed,scrub,'TOEFL, SimLex, far SimLex, BLESS, AwA, features',
              len(t.toe),len(t.sim),t.keep.sum(),len(t.cats),len(t.ani),transfer(np.eye(len(t.ani)),t.y)[1],flush=True)
        def log(label,m):
            row=t.score(m)
            results.append(dict(seed=seed,scrub=int(scrub),model=label,
                **{k:round(v,6) for k,v in row.items()}))
            print(label,*[f'{v:.4f}' for v in row.values()],flush=True)
        if seed==19:
            for l,m in t.exact(): log(l,m)
        for name in (['id','position','bag'] if not scrub else [])+['hop1','hop2']:
            log(name,t.binary(name))
        if scrub and seed==19:
            for width in (1,8,64): log(f'{64*width}bits',t.binary('hop2',width))
    with open(HERE/'results.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(results)
if __name__=='__main__': main()
