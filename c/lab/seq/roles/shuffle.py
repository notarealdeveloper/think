"""Destroy learned label assignment while preserving whole signatures
and approximate word frequency. Refit all class statistics afterwards."""
from roles import SIZES,cluster,fit,prior,train,score,read,new_pairs,np

for name in ('austen','shake','torah'):
    vocab,tr,te=read(name,'test')
    v=len(vocab)
    rng=np.random.default_rng(88)
    counts=np.bincount(tr,minlength=v)
    bins=np.floor(np.log2(counts)).astype(int)
    perm=np.arange(v)
    for k in np.unique(bins):
        members=np.flatnonzero(bins==k)
        perm[members]=rng.permutation(members)
    assert (bins==bins[perm]).all()
    _,shared=train(tr,v,sizes=[])
    heads=[]
    for k in SIZES:
        r=cluster(tr,v,k,k+3)[perm]
        heads.append((r,fit(r[tr],int(r.max())+1,5),prior(tr,v,r)))
    b,g=score((heads,shared),te)
    new=new_pairs(tr,te)
    print(name,'kept',int((perm==np.arange(v)).sum()),'of',v,
          'ppl %.4f novel2 %.4f top1 %.3f%%'%(2**b.mean(),2**b[new].mean(),100*np.mean(g==te[1:])))
