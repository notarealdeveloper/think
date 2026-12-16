"""Independent scalar checks for packed updates, scores and slot decoding."""
from build import *
from replicate import setup,comparisons
from measure import Tests
lib.center.restype=None

def bits(x): return np.unpackbits(x.view('u1'),axis=1,bitorder='little').astype('int64')

def check():
    n,width=80,4
    r=np.random.default_rng(110)
    a=sparse.csr_matrix(np.tri(n,k=-1,dtype='int32'))
    a=a.multiply(r.integers(0,2,(n,n),dtype="i4")).tocsr()
    a.eliminate_zeros()
    a=a.maximum(a.T).tocsr()
    z=random(n,width,73)
    x=random(n,width,89)
    role=random(n,width,99)
    keep=ids([math.isqrt(int(i))//2 for i in np.diff(a.indptr)])
    g=a.toarray().astype('i8')+np.diag(keep.astype('i8'))
    counts=g@bits(x)
    total=g.sum(1)[:,None]
    def audit(dest,tally,threshold):
        expect=np.where(total==0,bits(x),(2*tally+bits(z)>threshold))
        np.testing.assert_array_equal(bits(dest),expect)
    audit(bundle(z,a,x,keep=keep),counts,total)
    dst=np.empty_like(z)
    lib.center(*ptr(dst,x,z,a.indptr,a.indices,keep),n,width)
    twice=(total*2*counts.sum(0)+total.sum()//2)//total.sum()
    audit(dst,counts,twice)
    # Isolated and repeated addresses, very different degrees, and one long definition.
    lengths=ids([0,1,2,3,4,7,8,15,16,31,32,63,64,1150]+[1]*(n-14))
    off=ids(np.r_[0,np.cumsum(lengths)])
    edge=ids(r.integers(n,size=int(off[-1])))
    role=random(int(lengths.max()),width,991)
    dst=bundle(z,(off,edge),x,role)
    for i,b in enumerate(lengths):
        words=x[edge[off[i]:off[i+1]]]^role[:b]
        expected=2*bits(words).sum(0)+bits(z)[i]>b if b else bits(x)[i]
        np.testing.assert_array_equal(bits(dst)[i],expected)
    u=ids(np.arange(n))
    np.testing.assert_array_equal(similarity(z,u,u[::-1]),2*(bits(z)==bits(z)[::-1]).sum(1)-64*width)
    print('Scalar equivalence passed')

def audit():
    a=Tests(HERE/'data/webster-19-scrub')
    assert len(a.sim)==988 and len(a.toe)==39 and len(a.cats)==195
    assert a.g[a.sel][:,a.sel].nnz==0
    assert len(a.ani)==40
    for name in ['webster','sudo']:
        base=HERE/'data'/(name+'-19')
        above=np.load(base/'readback.npy')
        assert (above[:,3]==0).sum()==(255 if name=='webster' else 2564)
        assert np.min(above[:,4])==1
    sub,g,labels,far,_=setup()
    v=comparisons(labels,far)
    assert v.shape==(20784,7) and len(np.unique(v[:,0]))==387
    assert far[v[:,0,None],v[:,1:]].all()
    assert (labels[v[:,0,None]]==labels[v[:,1:4]]).all()
    assert (labels[v[:,4,None]]==labels[v[:,4:]]).all()
    assert (labels[v[:,0]]!=labels[v[:,4]]).all()
    print('Scrub, sampling, role readout and no-two-link checks passed')

if __name__=='__main__':
    check()
    audit()
