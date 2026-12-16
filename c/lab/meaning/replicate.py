"""Fresh categorization test. No Battig words from the discovery benchmarks.
Fixed four rounds, no learning. Only the scorer knows which classes go together.
"""
from build import *
from measure import classmeasures
from audit import animals,simlex,toefl,categories
from evaldata.source import battig
from collections import defaultdict
from hashlib import sha256
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

def sample():
    nc,names=json.loads((HERE/'data/webster-19/names.json').read_text())
    voc=set(names[:nc])
    drop=set(categories())|set(animals()[0])
    for x,y,_,_ in simlex(): drop.update((x,y))
    for q in toefl(): drop.update(q)
    opts=defaultdict(set)
    for w,label in battig():
        if w in voc and w not in drop: opts[w].add(label)
    groups=defaultdict(list)
    for w,c in opts.items():
        if len(c)==1: groups[next(iter(c))].append(w)
    chosen={}
    for group in sorted(groups):
        order=sorted(groups[group],key=lambda s:sha256(s.encode()).digest())
        if len(order)>=8:
            for w in order[:8]: chosen[w]=group
    return names,chosen

def setup():
    names,chosen=sample()
    wid={w:i for i,w in enumerate(names)}
    sub=ids([wid[w] for w in chosen])
    labels=np.array(list(chosen.values()))
    nameset={token for label in set(labels) for token in label.split()}
    cat=np.array([w in nameset for w in names])
    ban=np.array([w in chosen for w in names])
    coo=sparse.load_npz(HERE/'data/webster-19/links.npz').tocoo()
    coo.data[cat[coo.col] | (ban[coo.row]&ban[coo.col])]=0
    coo.eliminate_zeros()
    a=coo.tocsr()
    g=a.maximum(a.T).tocsr()
    touch=g[sub]
    assert not touch[:,sub].nnz
    far=(touch@touch.T).toarray()==0
    np.fill_diagonal(far,False)
    keep=ids([math.isqrt(int(i))//2 for i in np.diff(g.indptr)])
    return sub,g,labels,far,keep

def score(m,labels,far,tag):
    ok=~np.eye(len(labels),dtype=bool)
    ordinary=classmeasures(m,labels,ok)
    hard=classmeasures(m,labels,far)
    d=np.maximum(0,1-(m+m.T)/2)
    np.fill_diagonal(d,0)
    cut=cut_tree(linkage(squareform(d),method='average'),n_clusters=len(set(labels)))
    ari=adjusted_rand_score(labels,cut.ravel())
    print(tag,*['%.6f'%s for s in [*ordinary,*hard,ari]],flush=True)

def matrix(rows):
    n=len(rows)
    a,b=np.triu_indices(n,1)
    m=np.eye(n)
    m[a,b]=m[b,a]=similarity(rows,a,b)/(64*rows.shape[1])
    return m

def comparisons(labels,far):
    # For each anchor compare two groups of three, none connected to the
    # anchor by a one- or two-link path. Competing examples share a class.
    rng=np.random.default_rng(150)
    votes=[]
    for i,cl in enumerate(labels):
        own=np.flatnonzero(far[i] & (labels==cl))
        if len(own)<3: continue
        for c in np.unique(labels):
            if c==cl: continue
            other=np.flatnonzero(far[i] & (labels==c))
            if len(other)<3: continue
            votes.append((i,*rng.choice(own,3,replace=False),*rng.choice(other,3,replace=False)))
    return np.array(votes)

def prototypes(rows,labels,far):
    v=comparisons(labels,far)
    def dist(j):
        a,b,c=(rows[v[:,j+k]] for k in range(3))
        center=(a&b)|((a^b)&c)
        return np.bitwise_count(rows[v[:,0]]^center).sum(axis=1)
    a,b=dist(1),dist(4)
    return len(v),len(set(v[:,0])),(a<b).sum(),(a==b).sum(),np.mean((a<b)+.5*(a==b))

def linear(g,sub,k,center):
    # Full precision, no hashing. Rows of a four-step random walk.
    # Centered variant subtracts the stationary distribution after walking.
    adj=g.astype('f')+sparse.diags(k.astype('f'))
    deg=np.asarray(adj.sum(1)).ravel()
    walk=(sparse.diags(1/np.maximum(1,deg))@adj).tocsr()
    x=walk[sub]
    x=(x@walk).toarray().T.copy()
    for _ in range(2): x=walk.T.tocsr()@x
    if center: x-=deg[:,None]/deg.sum()
    x/=np.maximum(1e-9,np.sqrt((x*x).sum(0)))
    return (x.T@x).astype('d')

def main():
    sub,g,labels,far,keep=setup()
    print(len(sub),'words,',len(set(labels)),'classes')
    print('method AUC nearest n far_AUC far_nearest far_n ARI')
    lib.center.restype=None
    for seed in (19,20,21):
        z=random(g.shape[0],512,seed)
        if seed==19:
            score(matrix(z[sub]),labels,far,'identity')
            print('null prototypes',*prototypes(z[sub],labels,far))
            x=z
            for _ in range(4): x=bundle(z,g,x,keep=keep)
            score(matrix(x[sub]),labels,far,'ordinary4')
            print('ordinary prototypes',*prototypes(x[sub],labels,far))
            del x
        x=z
        for i in range(4):
            dst=np.empty_like(x)
            lib.center(*ptr(dst,x,z,g.indptr,g.indices,keep),len(z),512)
            x=dst
            if i==0: score(matrix(x[sub]),labels,far,'center1-'+str(seed))
        rows=x[sub]
        score(matrix(rows),labels,far,'center4-'+str(seed))
        print('three examples',seed,*prototypes(rows,labels,far),flush=True)
        np.save(HERE/'data'/f'confirm{seed}.npy',rows)
        del x,z,dst
    for c in (False,True):
        m=linear(g,sub,keep,c)
        score(m,labels,far,'walk4-centered' if c else 'walk4')
        v=comparisons(labels,far)
        def cosine(j):
            a=v[:,j:j+3]
            norm=np.sqrt(np.maximum(m[a[:,:,None],a[:,None,:]].sum((1,2)),1e-12))
            return m[v[:,0,None],a].sum(1)/norm
        d=cosine(1)-cosine(4)
        print('walk prototypes',c,np.mean((d>1e-8)+.5*(abs(d)<=1e-8)))

if __name__=='__main__': main()
