"""Independent whole-word evidence for testing possible internal boundaries."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build import HERE,webster,ids,np,sparse,ptr,lib,random,json,math
ROOT=HERE/'data/webster-19'
DATA=HERE/'data/morph'
def encode(redact=True):
    nd,names=json.loads((ROOT/'names.json').read_text())
    data=webster.definitions()
    # No direct mention of an exact substring or superstring, in either
    # direction. Also redact the direct pairs used in the negation probe.
    ban=set()
    for w,v in data.items():
        if len(v)>1 and v[0]=='not':
            ban.add((w,v[1]))
            ban.add((v[1],w))
    a=sparse.load_npz(ROOT/'links.npz').tocoo()
    def legal(i,j):
        x,y=names[i],names[j]
        return not (x in y or y in x or x=='not' or y=='not' or (x,y) in ban)
    keep=np.fromiter((legal(i,j) for i,j in zip(a.row,a.col)),dtype='bool')
    if not redact: keep[:]=True
    a.data[~keep]=0
    print('removed',len(keep)-keep.sum(),'of',a.nnz,flush=True)
    a.eliminate_zeros()
    a=a.tocsr()
    g=a.maximum(a.T).tocsr()
    DATA.mkdir(parents=True,exist_ok=True)
    if redact: np.save(DATA/'degree.npy',np.diff(g.indptr))
    k=ids([math.isqrt(int(i))//2 for i in np.diff(g.indptr)])
    z=random(len(names),512,19)
    lib.center.restype=None
    x=z
    for j in range(4):
        y=np.empty_like(x)
        lib.center(*ptr(y,x,z,g.indptr,g.indices,k),len(z),512)
        x=y
    np.save(DATA/('codes.npy' if redact else 'complete.npy'),x)
    print(nd,len(x),int((np.diff(g.indptr)[:nd]==0).sum()),flush=True)

if __name__=='__main__':
    encode()
    encode(False)
