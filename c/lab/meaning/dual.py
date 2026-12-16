"""One 32,768-bit row with independently addressable order and meaning."""
from build import *
from measure import Tests

def dual(source):
    root=HERE/'data'/(source+'-19')
    d=dictionary.definitions() if source=='sudo' else webster.definitions()
    nd,names=json.loads((root/'names.json').read_text())
    idx={x:i for i,x in enumerate(names)}
    pos=np.load(root/'position.npy',mmap_mode='r')
    off,tape=write(d,names,idx)
    roles=random(int(np.diff(off).max()),128,19^0x624bcfe)
    # In the Webster evaluation only the association half uses the redacted graph.
    graphroot=root if source=='sudo' else HERE/'data/webster-19-scrub'
    a=sparse.load_npz(graphroot/'links.npz')
    g=a.maximum(a.T).tocsr()
    keep=ids([math.isqrt(int(i))//2 for i in np.diff(g.indptr)])
    lib.center.restype=None
    z=random(len(names),512,19)
    x=np.ascontiguousarray(z[:,128:])
    ref=x
    for _ in range(4):
        dst=np.empty_like(x)
        lib.center(*ptr(dst,x,ref,g.indptr,g.indices,keep),len(z),384)
        x=dst
    obj=np.concatenate([pos[:,:128],x],axis=1)
    assert obj.shape==(len(names),512)
    np.save(root/'object.npy',obj)
    np.save(root/'lengths.npy',np.diff(off))
    print(source,'bytes per word',obj.strides[0],flush=True)
    readback(np.ascontiguousarray(obj[:,:128]),np.ascontiguousarray(z[:,:128]),
             roles,off,tape,256 if source=='webster' else len(tape))
    if source=='webster':
        t=Tests(graphroot)
        mirror=np.load(graphroot/'center4.npy')
        np.testing.assert_array_equal(obj[t.sel,128:],mirror[:,128:])
        from replicate import matrix
        print('semantic channels only',t.score(matrix(obj[t.sel,128:])))
    else:
        for w in ['machine','computer','tree']:
            print(w,'vs life',similarity(obj[:,128:],[idx[w]],[idx['life']])[0]/24576)
if __name__=='__main__':
    dual('sudo')
    dual('webster')
