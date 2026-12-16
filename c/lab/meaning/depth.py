"""Exploratory. Repeat exactly the same local rule, measuring each depth."""
from measure import *
from build import random,bundle,lib,ptr
lib.center.restype=None
import time

def study(seed,steps=8,center=False):
    t=Tests(HERE/'data'/f'webster-{seed}-scrub')
    keep=ids([math.isqrt(int(i))//2 for i in np.diff(t.g.indptr)])
    z=random(len(t.g.indptr)-1,512,seed)
    x=z if center else np.load(t.folder/'hop2.npy')
    for i in range(1 if center else 3,steps+1):
        start=time.perf_counter()
        if center:
            dst=np.empty_like(x)
            lib.center(*ptr(dst,x,z,t.g.indptr,t.g.indices,keep),len(z),512)
            x=dst
        else:
            x=bundle(z,t.g,x,keep=keep)
        pairs=t.sel
        a,b=np.triu_indices(len(t.words),1)
        v=similarity(x[pairs],a,b)/32768
        m=np.eye(len(pairs))
        m[a,b]=m[b,a]=v
        np.save(t.folder/(('center' if center else 'slice')+str(i)+'.npy'),x[pairs])
        r=t.score(m)
        print(seed,i,round(time.perf_counter()-start,3),round(v.mean(),6),round(v.std(),6),
              *[round(float(u),6) for u in r.values()], flush=True)

if __name__=='__main__':
    print('seed depth seconds mean_cos sd_cos toefl sim far_sim class_auc nearest anchors far_auc far_nearest far_anchors traits_rho traits_auc',flush=True)
    import sys
    for s in (19,20,21): study(s,center="--center" in sys.argv)
