"""Paired circular block bootstrap of held-out token losses.

Each replicate draws contiguous blocks with replacement, wrapping at the end,
and truncates the last block to the original stream length. Both models see
the same positions. The 95% percentile intervals measure sensitivity to spans
of this one fixed test stream per corpus. Models and episode predictions are
not refit or replayed. This is neither evidence of independent samples nor a
test of significance, and it cannot capture variation across training runs.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent/'data'
SEED, DRAWS = 20261216, 10000
PAIRS = [('bits','literal+roles','transformer'),
         ('bits','literal+roles+transformer','literal+transformer'),
         ('base','literal+roles','literal'),
         ('base','literal+roles+transformer','literal+transformer')]


def interval(delta, block):
    n = len(delta)
    assert block <= n and np.isfinite(delta).all()
    # Reuse the same block starts across all comparisons of the same length.
    rng = np.random.default_rng(SEED)
    lengths = np.minimum(block,n-np.arange(0,n,block))
    starts = rng.integers(n,size=(DRAWS,len(lengths)))
    sums = np.cumsum(np.r_[0.,delta,delta[:block-1]])
    means = (sums[starts+lengths]-sums[starts]).sum(axis=1)/n
    return np.quantile(means,[.025,.975])


if __name__ == '__main__':
    print('Paired circular blocks, seed',SEED,'draws',DRAWS)
    print('Mean bits/token A minus B. Negative favors A. 95% percentile intervals.')
    print('One fixed stream per corpus. No refitting or significance claims.')
    print('corpus n field A B delta lo512 hi512 lo1024 hi1024')
    for name in ('shake','austen','torah'):
        path = ROOT/name
        n = (path/'test.bin').stat().st_size//2 - 1
        for key,a,b in PAIRS:
            with np.load(path/f'run_{a}.npz') as x, np.load(path/f'run_{b}.npz') as y:
                assert x[key].shape == y[key].shape == (n,)
                delta = x[key].astype(float) - y[key]
            vals = (delta.mean(),*interval(delta,512),*interval(delta,1024))
            print(name,n,key,a,b,*(f'{v:+.6f}' for v in vals))
