"""Every cut competes. Learn the effect of a fragment from other words.
No boundary annotation used for fitting. No sequence forecasting.
"""
from collections import defaultdict
from encode import np, DATA, ROOT,json
from gold import gold


def cuts(w,ix):
    for k in range(1,len(w)):
        x,y=w[:k],w[k:]
        # Two hypotheses about which child is the base. No list of affixes.
        if len(y)>=2 and y in ix: yield ('left',x),y,k
        if len(x)>=2 and x in ix: yield ('right',y),x,k


def signs(a,ix):
    return 2*np.unpackbits(a[np.asarray(ix)].view('u1'),axis=1).astype('i1')-1


def fit(z,pairs):
    # MSE-optimal common translation and Hamming-optimal common XOR.
    # Return integer sufficient statistics. No per-test-word optimization.
    n=len(pairs)
    delta=np.zeros(32768,dtype='i4')
    flips=np.zeros_like(delta)
    for i in range(0,n,128):
        w,b=map(list,zip(*pairs[i:i+128]))
        x,y=signs(z,b),signs(z,w)
        delta+=(y-x).sum(0,dtype='i4')
        flips+=(x!=y).sum(0,dtype='i4')
    return delta, (2*flips>n).astype('i1')


def evaluate():
    nd,names=json.loads((ROOT/'names.json').read_text())
    ix={w:i for i,w in enumerate(names[:nd])}
    z=np.load(DATA/'codes.npy',mmap_mode='r')
    test={w:set(c) for w,c in gold() if w in ix}
    # Hold all evaluation words out on both sides. The dictionary graph
    # remains common because it is the fixed source of whole-word evidence.
    rows=defaultdict(list)
    for w in ix:
        if w not in test:
            for key,b,_ in cuts(w,ix):
                if b not in test: rows[key].append((ix[w],ix[b]))
    probes=defaultdict(list)
    for w in test:
        for key,b,k in cuts(w,ix): probes[key].append((w,b,k))
    print(len(test),'test words,',len(probes),'distinct oriented fragments')
    for role in ('left','right'):
        print('assimilate',role,[(k,key[1],base,len(rows[key])) for key,base,k in cuts('assimilate',ix) if key[0]==role])
    groups=defaultdict(list)
    changed=0
    for key,v in probes.items():
        pairs=rows[key]
        n=len(pairs)
        if n<3: continue
        delta,mask=fit(z,pairs)
        changed+=int(mask.sum()>0)
        # A fixed effect's squared norm is constant within each comparison.
        for i in range(0,len(v),128):
            subset=v[i:i+128]
            x=signs(z,[ix[b] for w,b,k in subset])
            y=signs(z,[ix[w] for w,b,k in subset])
            raw=(x*y).sum(1)
            translated=raw+(y-x)@delta/n
            xor=(x*y*(1-2*mask)).sum(1)
            shift=(y-x)@delta/n
            for (w,b,k),s1,s2,s3,s4 in zip(subset,raw,translated,xor,shift):
                groups[key,len(b)].append((k in test[w],w,k,s1,s2,s3,s4))
    print('fragments with at least one XOR bit changed',changed)
    # Average over all within-group positive vs negative comparisons,
    # conditioning on the exact piece, side, and length of the other piece.
    for role in ['left','right','both']:
        totals=np.zeros(4)
        per_key=defaultdict(list)
        count=nitems=ngroups=0
        for (key,length),g in groups.items():
            if role!='both' and key[0]!=role: continue
            yes=np.array([u[3:] for u in g if u[0]])
            no=np.array([u[3:] for u in g if not u[0]])
            if not len(yes) or not len(no): continue
            ngroups+=1
            nitems+=len(g)
            for start in range(0,len(yes),32):
                diff=yes[start:start+32,None,:]-no[None,:,:]
                perf=(diff>0)+.5*(diff==0)
                totals+=perf.sum((0,1))
                count+=int(np.prod(diff.shape[:2]))
                per_key[key].append(perf.reshape(-1,4))
        macro=np.mean([np.vstack(a).mean(0) for a in per_key.values()],0)
        print(role,ngroups,'mixed groups',len(per_key),'fragments',nitems,'items',count,'comparisons')
        print('base, translation, xor, shift margin',*np.round(totals/count,5))
        print('equal weight per fragment',*np.round(macro,5))


if __name__=='__main__': evaluate()
