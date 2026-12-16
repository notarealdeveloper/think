"""Can one translation stand for 'not'? A cross-prefix test on fixed signs."""
from collections import defaultdict
from encode import DATA, ROOT, json, np, webster

OTHERS = ('in','im','il','ir','dis','non')
CONTROLS = ('re','pre','co','sub','out','over','under','super')


def main():
    d = webster.definitions()
    names = json.loads((ROOT/'names.json').read_text())[1]
    ids = {w:i for i,w in enumerate(names)}
    deg = np.load(DATA/'degree.npy')
    a = np.load(DATA/'codes.npy', mmap_mode='r')
    assert a.shape == (len(names),512) and a.dtype == np.uint64

    def pairs(prefixes, negative):
        for w in sorted(d):
            for p in prefixes:
                x = w[len(p):]
                if not w.startswith(p) or x not in d:
                    continue
                if negative and d[w][:2] != ['not', x]:
                    continue
                if not negative and d[w][0] == 'not':
                    continue
                u,v = ids[x], ids[w]
                if deg[u] and deg[v]:
                    yield u,v

    def disjoint(rows, used):
        # No repeated endpoint within a set or across successive sets.
        for x,y in rows:
            if x not in used and y not in used:
                used.update((x,y))
                yield x,y

    used = set()
    test = list(disjoint(pairs(('un',),True), used))
    train = list(disjoint(pairs(OTHERS,True), used))
    controls = list(disjoint(pairs(CONTROLS,False), used))
    print('source entries beginning not X',sum(len(v)>1 and v[0]=='not' for v in d.values()))
    print('disjoint eligible training, test and other-prefix pairs',len(train),len(test),len(controls))

    def bucket(i):
        return int(deg[i]).bit_length()
    def key(pair):
        x,y = pair
        return bucket(x),bucket(y),len(names[x])//3,len(names[y])-len(names[x])
    groups = defaultdict(list)
    for pair in controls:
        groups[key(pair)].append(pair)
    matched,other = [],[]
    for pair in test:
        if groups[key(pair)]:
            matched.append(pair)
            other.append(groups[key(pair)].pop())
    assert len(matched) and all(key(t)==key(c) for t,c in zip(matched,other))

    def vectors(rows):
        x,y = np.array(rows).T
        # +1 and -1 are exact so the statistics below can use integer arithmetic.
        def signs(i):
            return 2*np.unpackbits(a[i].view('u1'),axis=1).astype('i1')-1
        return signs(x), signs(y)

    x,y = vectors(train)
    n = len(train)
    delta = (y-x).sum(axis=0,dtype='i4')
    assert np.array_equal(delta,(np.roll(y,1,axis=0)-x).sum(axis=0))
    # An XOR mask gives an exact involution and minimizes training bit
    # errors independently in each lane. A Householder reflection reverses
    # the fitted direction at a plane through the two training centroids.
    f=(x!=y).sum(0)
    flip=2*f>n
    tx,ty=vectors(test)
    print('XOR mask, bits changed',int(flip.sum()),'involution verified',
          np.array_equal((tx<0)^flip^flip,tx<0))
    print('un- bit error %, copy, XOR, oracle XOR',*np.round([
          100*(tx!=ty).mean(),100*((tx!=ty)^flip).mean(),
          100*np.minimum((tx!=ty).mean(0),(tx==ty).mean(0)).mean()],5))
    unit=delta/np.linalg.norm(delta)
    mid=((x+y)@unit).mean()/2
    def reflect(t):
        return t-2*(t@unit-mid)[:,None]*unit
    assert np.allclose(reflect(reflect(tx)),tx)
    print('un- SSE reflection %.4f, signs flipped %.4f%%'%
          (np.square(reflect(tx)-ty).sum(1).mean(),100*(np.sign(reflect(tx))!=tx).mean()))
    size = np.sum(delta.astype('i8')**2)/n**2
    print('||delta||^2 %.4f, invariant under shuffling training partners' % size)
    print('max |delta[j]| %.5f' % (np.abs(delta).max()/n))
    print('set, n, direction%, smaller_degree%, baseline_SSE, translated_SSE, reduction%, mean_dot, shuffled_dot')
    for label,rows in [('un',test),('un_matched',matched),('control',other)]:
        x,y = vectors(rows)
        # Direction is a within-pair comparison. Count exact ties as half.
        margin = (y-x) @ delta
        def rate(v):
            return 100*((v>0).mean()+0.5*(v==0).mean())
        smaller = np.array([int(deg[u])-int(deg[v]) for u,v in rows])
        loss = np.square(y-x).sum(axis=1).mean()
        moved = loss + size - 2*margin.mean()/n
        dot = (x*y).sum(axis=1).mean()
        # Mean dot over every mismatched pairing of these same endpoints.
        wrong = (x.sum(axis=0)@y.sum(axis=0)/len(x)-dot)/(len(x)-1)
        print('%s %d %.2f %.2f %.1f %.1f %+.4f %.1f %.1f' %
              (label,len(rows),rate(margin),rate(smaller),loss,moved,
               100*(1-moved/loss),dot,wrong))
        if label == 'un':
            mean = (y-x).mean(axis=0)
            print('un oracle SSE reduction ceiling %+.4f%%' % (100*(mean@mean)/loss))
            print('un changes after rounding to signs',int((np.sign(n*x.astype('i4')+delta)!=x).sum()))
        if label=='un_matched':
            first = margin
        if label=='control':
            print('matched: stronger directional margin for negative than control %.2f%%' %
                  rate(first-margin))
    print('examples',[(names[x],names[y]) for x,y in test[:6]])

if __name__=='__main__':
    main()
