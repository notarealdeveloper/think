"""Ask about every cut of an arbitrary string. Keep ungrounded spans explicit."""
from encode import *
from build import ptr
from cuts import cuts, fit, signs
from gold import gold
from collections import defaultdict
import ctypes as ct
import sys
ops=ct.CDLL(str(Path(__file__).with_name('spans.so')))
ops.join_words.restype=ops.byte_word.restype=None

def byte(c):
    x=np.empty(512,dtype='uint64')
    ops.byte_word(*ptr(x),int(c))
    return 1,x

def join(a,b):
    size,x=a
    more,y=b
    out=np.empty(512,dtype='uint64')
    ops.join_words(*ptr(out,x),ct.c_size_t(size),*ptr(y))
    return size+more,out

def lattice(text):
    # O(n^2) space to materialize a small example. Production keys should
    # be built lazily. Chart offsets here are bytes, not Unicode graphemes.
    data=text.encode('utf8')
    spans={}
    for start in range(len(data)):
        item=0,np.zeros(512,dtype='uint64')
        for end in range(start+1,len(data)+1):
            item=join(item,byte(data[end-1]))
            spans[start,end]=item
    return spans

def check(text):
    spans=lattice(text)
    total=0
    for (i,j),(n,word) in spans.items():
        for cut in range(i+1,j):
            m,z=join(spans[i,cut],spans[cut,j])
            assert m==n and np.array_equal(z,word)
            total+=1
    return len(spans),total

def inspect(items):
    nd,names=json.loads((ROOT/'names.json').read_text())
    ix={w:i for i,w in enumerate(names[:nd])}
    z=np.load(DATA/'codes.npy',mmap_mode='r')
    # Fit only the families relevant to this inquiry. Blinding applies
    # to both endpoints and prevents constructing a child from its parent.
    blocked={w for w,_ in gold()} | set(items)
    wanted={tag for w in items for tag,_,_ in cuts(w,ix)}
    train=defaultdict(list)
    for w in ix:
        if w in blocked: continue
        for tag,b,k in cuts(w,ix):
            if tag in wanted and b not in blocked: train[tag].append((ix[w],ix[b]))
    for w in items:
        print('span',w,'substrings and equivalent joins',*check(w))
        if w not in ix:
            print('No independent whole in this dictionary.')
            continue
        whole=signs(z,[ix[w]])[0]
        for k in range(1,len(w)):
            l,r=w[:k],w[k:]
            print(' ',l,'|',r,end=' ')
            if l in ix and r in ix:
                left,right=signs(z,[ix[l],ix[r]])
                print('literal SSE',np.square(whole-left-right).sum(),end=' ')
            for side,a,b in [('left',l,r),('right',r,l)]:
                if b not in ix or len(b)<2: continue
                rows=train[side,a]
                print(side,'witnesses',len(rows),end=' ')
                if len(rows)>=3:
                    effect,_=fit(z,rows)
                    base=signs(z,[ix[b]])[0]
                    print('SSE',round(np.square(whole-base-effect/len(rows)).sum(),1),end=' ')
            print('·')
if __name__=='__main__':
    inspect(sys.argv[1:] or ['assimilate','goldfish','unhappy','not living'])
