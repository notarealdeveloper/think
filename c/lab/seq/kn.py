"""Unpruned interpolated modified Kneser–Ney control. Run from c/lab/seq."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import process_time
import numpy as np


def windows(tokens, n, width):
    """Injectively pack each n-token window, oldest in the high bits."""
    assert 1 <= n <= len(tokens) and width*n <= 64
    result = np.zeros(len(tokens)+1-n, dtype=np.uint64)
    for i in range(n):
        result <<= width
        result |= tokens[i:i+len(result)]
    return result


def discounts(counts):
    # Chen & Goodman, 1998. Arrays indexed by min(count,3).
    _, a, b, c, d = map(int, np.bincount(np.minimum(counts,5), minlength=6)[:5])
    y = a/(a+2*b) if a+2*b else 0
    values = [0.]
    for i, x, z in [(1,a,b),(2,b,c),(3,c,d)]:
        value = i - (i+1)*y*z/x if x else 0
        values.append(value if 0 < value < i else 0.75)
    return np.array(values)


@dataclass
class Level:
    context: np.ndarray
    offsets: np.ndarray
    backoff: np.ndarray
    words: np.ndarray
    residual: np.ndarray

    def add(self, p, history):
        """p already contains the suffix distribution. Interpolate in place."""
        idx = np.searchsorted(self.context,history)
        idx = np.minimum(idx,len(self.context)-1)
        rows = np.flatnonzero(self.context[idx] == history)
        if not len(rows):
            return
        idx = idx[rows]
        # Missing contexts have backoff weight one and zero residual.
        alpha = np.ones(len(history))
        alpha[rows] = self.backoff[idx]
        p *= alpha[:,None]
        start = self.offsets[idx]
        length = self.offsets[idx+1]-start
        stop = length.cumsum()
        slots = np.arange(stop[-1]) + np.repeat(start+length-stop,length)
        p[np.repeat(rows,length), self.words[slots]] += self.residual[slots]


def fit(t, vocab, order):
    width = (vocab-1).bit_length()
    assert 1 < vocab <= 65536 and order*width <= 64 and t.max() < vocab
    levels = []
    # At the highest order use ordinary counts. Each lower count is the
    # number of *distinct* immediately preceding token IDs, not occurrences.
    keys, counts = np.unique(windows(t,order,width),return_counts=True)
    for n in range(order,1,-1):
        d = discounts(counts)[np.minimum(counts,3)]
        history, first = np.unique(keys >> width,return_index=True)
        offsets = np.append(first,len(keys))
        total = np.add.reduceat(counts,first)
        alpha = np.add.reduceat(d,first) / total
        words = (keys & ((1 << width)-1)).astype(np.uint16)
        residual = (counts-d) / np.repeat(total,np.diff(offsets))
        levels.append(Level(history,offsets,alpha,words,residual))
        # Recover raw support of the immediately shorter order. The only
        # n-gram missing from suffixes of (n+1)-grams can be the initial
        # n-gram. Include that boundary type when counting lower orders.
        support = keys
        if n < order:
            initial = windows(t[:n], n, width)[0]
            if not np.any(support == initial):
                support = np.append(support, initial)
        keys, counts = np.unique(support & ((1 << ((n-1)*width))-1),return_counts=True)

    # Spread one pseudo-observation uniformly over the whole vocabulary.
    unigram = np.full(vocab,1/vocab)
    unigram[keys] += counts
    unigram /= unigram.sum()
    return unigram, levels[::-1], width


def distributions(model, t, batch=128):
    unigram, levels, width = model
    # Target row i predicts t[i+1]. Before i >= k-1 there is no k-word suffix.
    history = [windows(t[:-1],k,width) for k in range(1,len(levels)+1)]
    for i in range(0,len(t)-1,batch):
        end = min(i+batch,len(t)-1)
        p = np.broadcast_to(unigram,(end-i,len(unigram))).copy()
        for j, level in enumerate(levels):
            start = max(j,i)
            if start < end:
                level.add(p[start-i:],history[j][start-j:end-j])
        assert np.allclose(p.sum(1),1,atol=1e-11,rtol=0) and p.min()>0
        yield p


def score(model, t):
    bits = np.empty(len(t)-1)
    guess = np.empty(len(t)-1,dtype=np.uint16)
    i = 0
    for p in distributions(model,t):
        j = i+len(p)
        bits[i:j] = -np.log2(p[np.arange(len(p)),t[i+1:j+1]])
        guess[i:j] = p.argmax(1)
        i = j
    assert i == len(t)-1
    return bits,guess


def new_pairs(train,t):
    # Index 0 predicts the second token, before any two-word prefix exists.
    mask = np.zeros(len(t)-1,dtype=bool)
    seen = np.unique(windows(train[:-1],2,16))
    mask[1:] = ~np.isin(windows(t[:-1],2,16),seen,kind='sort')
    return mask


def experiment(directory):
    v = len((directory/"vocab.txt").read_text().splitlines())
    train,valid,test = (np.fromfile(directory/(s+".bin"),dtype="<u2")
                        for s in ("train","valid","test"))
    print(directory.name, "V",v,"sizes",len(train),len(valid),len(test))
    novel = new_pairs(train,test)
    for k in (1,2,3,5):
        tick = process_time()
        model = fit(train,v,k)
        elapsed = process_time()-tick
        size = model[0].nbytes+sum(a.nbytes for m in model[1] for a in vars(m).values())
        print(k,"gram  fit_cpu_s %.4f  packed_arrays_bytes %d" % (elapsed,size))
        export = {}
        for label,t in [("valid",valid),("test",test)]:
            tick = process_time()
            bits,guess = score(model,t)
            elapsed = process_time()-tick
            hit = guess == t[1:]
            print("  %-5s  n %d  bits %.6f  ppl %.4f  hit_pct %.4f  eval_cpu_s %.4f" %
                  (label,len(bits),bits.mean(),2**bits.mean(),100*hit.mean(),elapsed))
            prefix = "valid_" if label=="valid" else ""
            export.update({prefix+"bits":bits,prefix+"hit":hit,prefix+"guess":guess})
        for label,m in [("new2",novel),("known-target",test[1:]!=0)]:
            if m.any():
                print("  %-12s  n %d  bits %.6f  ppl %.4f  hit_pct %.4f" %
                      (label,m.sum(),bits[m].mean(),2**bits[m].mean(),100*hit[m].mean()))
        if k == 5:
            np.savez(directory/"kn.npz",new2=novel,**export)


def check():
    """Compare every output to direct counting, including a unique first prefix."""
    from collections import Counter
    r = np.random.default_rng(5897)
    train = np.r_[6,r.integers(0,6,97)].astype(np.uint16)
    target = np.r_[train[:12],0,0,1,2,4,5,7].astype(np.uint16)
    tr,te = train.tolist(),target.tolist()
    for order in [1,2,3,5]:
        out = np.vstack(list(distributions(fit(train,8,order),target,batch=3)))
        for i,row in enumerate(out,1):
            for n in range(1,min(i+1,order)+1):
                if n==order:
                    keys = Counter(tuple(tr[j:j+n]) for j in range(len(tr)-n+1))
                else:
                    types = set(tuple(tr[j:j+n+1]) for j in range(len(tr)-n))
                    keys = Counter(g[1:] for g in types)
                c = np.array([keys[tuple(te[i-n+1:i])+ (w,)] for w in range(8)])
                if n == 1:
                    p = (c+1/8)/(c.sum()+1)
                elif c.sum():
                    d = discounts(np.array(list(keys.values())))[np.minimum(c,3)]
                    p = (c-d+d.sum()*p)/c.sum()
            np.testing.assert_allclose(row,p,atol=1e-13)
    print("Direct count checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names",nargs="*",help="directory names inside data/")
    args = parser.parse_args()
    check()
    for name in args.names:
        experiment(Path("data")/name)
