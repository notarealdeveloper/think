"""Compare one exact parent lookup with a trained bilinear attention head.

Run as python3 learn.py with NumPy. No downloads. The desired value is
the matching row's one-hot position, so reading it by softmax attention
gives a distribution over row indices. Logit = q W k^T / sqrt(32).
The learned W combines Q and K projections without a rank constraint.
Only the comparator and this measurement harness use floating point.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from time import process_time
import numpy as np
import ctypes as ct
from pathlib import Path

lib = ct.CDLL(str(Path(__file__).resolve().with_name("keys.so")))
lib.init_keys.argtypes = [ct.c_uint64]
lib.init_keys.restype = ct.c_int
lib.recode.argtypes = [ct.c_size_t]+[ct.c_void_p]*3
lib.score_keys.argtypes = [ct.c_size_t,ct.c_size_t]+[ct.c_void_p]*3
lib.recode.restype = lib.score_keys.restype = None

def recode(ids, y):
    ids = np.ascontiguousarray(ids,dtype=np.uint32)
    y = np.ascontiguousarray(y,dtype=np.int64)
    mix = np.empty_like(ids)
    rs = np.empty(ids.shape,dtype=np.uint64)
    score = np.empty(ids.shape,dtype=np.uint8)
    lib.recode(ids.size, ids.ctypes.data,mix.ctypes.data,rs.ctypes.data)
    lib.score_keys(*ids.shape,rs.ctypes.data,y.ctypes.data,score.ctypes.data)
    assert np.all((score<=7) | (score==16)) and np.all((score==16).sum(1)==1)
    return signs(mix), score.astype('f')


D, N, BATCH, TEST = 32, 16, 64, 512
SNAPS = (64, 1024, 16384, 262144)
SEEDS = (101, 202, 303)
SIZES = (16, 128, 1024, 4096)
BITS = np.uint32(1) << np.arange(D, dtype=np.uint32)
SCALE = np.float32(D ** -0.5)


def signs(ids):
    x = ((ids[..., None] & BITS) != 0).astype(np.float32)
    x *= 2
    x -= 1
    return x


def data(rng):
    # Sample without replacement across *both* splits. Reserve the exact
    # queries and all Hamming-1 neighbors for the hard 128-row tables.
    q = rng.integers(1 << D, size=(TEST, 1), dtype=np.uint32)
    nearby = np.column_stack((q, q ^ BITS))
    assert np.unique(nearby).size == nearby.size
    # Reverse the stress test. The binary matrix is orthogonal over GF(2),
    # so its transpose takes a one-bit perturbation back to raw key space.
    basis,_ = recode(BITS[None,:],np.zeros(1,dtype=np.int64))
    flips = ((basis[0].T > 0).astype(np.uint32) @ BITS)
    reverse = np.column_stack((q, q ^ flips))
    mixed,_ = recode(reverse,np.zeros(TEST,dtype=np.int64))
    assert np.all((mixed[:,1:] != mixed[:,:1]).sum(axis=2) == 1)
    reserve = np.unique(np.concatenate((nearby.ravel(),reverse.ravel())))
    needed = SNAPS[-1] * N + TEST * SIZES[-1]
    raw = rng.integers(1 << D, size=needed + 20000, dtype=np.uint32)
    pool = np.concatenate((reserve, raw))
    # Preserve draw order so row order carries no information about ID.
    first = np.unique(pool, return_index=True)[1]
    first.sort()
    unique = pool[first[reserve.size:reserve.size + needed]]
    train = unique[:SNAPS[-1] * N].reshape(-1, N)
    test = unique[SNAPS[-1] * N:].reshape(TEST, SIZES[-1])
    cases = []
    for n in SIZES:
        # Fresh query selection, common random distractor prefixes.
        cases.append((test[:, :n], rng.integers(n, size=TEST)))
    hard = np.column_stack((nearby, test[:, :128-nearby.shape[1]]))
    row = np.arange(TEST)
    col = rng.integers(128, size=TEST)
    hard[row, 0], hard[row, col] = hard[row, col].copy(), hard[row, 0].copy()
    assert np.array_equal(hard[row, col], q[:, 0])
    cases.append((hard, col))
    back = np.column_stack((reverse, test[:, :128-reverse.shape[1]]))
    back[row, 0], back[row, col] = back[row, col].copy(), back[row, 0].copy()
    assert np.array_equal(back[row,col], q[:,0])
    cases.append((back, col))
    return train, cases


def fit(rng, train):
    # Adam on exact full-softmax cross entropy. One pass over independent
    # tables. CPU time includes tokenization, forward, backward and Adam.
    w = rng.standard_normal((D, D), dtype=np.float32) * SCALE
    models = [('random', w.copy(), 0)]
    m, v = np.zeros_like(w), np.zeros_like(w)
    row = np.arange(BATCH)
    start = process_time()
    for step, i in enumerate(range(0, len(train), BATCH), 1):
        k = signs(train[i:i+BATCH])
        target = rng.integers(N, size=BATCH)
        q = k[row, target]
        # [batch, N] logits. Subtracting a constant stabilizes exp.
        s = np.einsum('bd,bnd->bn', q @ w, k) * SCALE
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        p[row, target] -= 1
        grad = q.T @ np.einsum('bn,bnd->bd', p, k) * (SCALE / BATCH)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        mh, vh = m / (1 - 0.9**step), v / (1 - 0.999**step)
        w -= 0.03 * mh / (np.sqrt(vh) + 1e-8)
        if i + BATCH in SNAPS:
            models.append((str(i+BATCH), w.copy(), process_time() - start))
    return models


def evaluate(models, cases, rng):
    # Same held-out queries for all models. Values = I_N, so top-1 is
    # the selected parent and mass measures soft value recovery directly.
    scores = np.zeros((len(models), len(cases), 3))
    for c, (ids, targets) in enumerate(cases):
        for i in range(0, TEST, 16):
            k = signs(ids[i:i+16])
            y = targets[i:i+16]
            # Alternate value projection. Each node also carries a random
            # 32-bit pointer to the next table. All heads see the same values.
            v = signs(rng.integers(1 << D, size=k.shape[:2], dtype=np.uint32))
            row = np.arange(len(y))
            mixed,rs = recode(ids[i:i+16],y)
            for j, (name, w, _) in enumerate(models):
                features = mixed if name.startswith('mix') else k
                q = features[row, y]
                if name == 'RS':
                    s = rs
                else:
                    s = np.einsum('bd,bnd->bn', q @ w, features) * SCALE
                scores[j, c, 0] += np.count_nonzero(s.argmax(1) == y)
                p = np.exp(s - s.max(axis=1, keepdims=True))
                scores[j, c, 1] += (p[row,y] / p.sum(axis=1)).sum()
                # Decode each attended sign. Normalizing by sum(p) is
                # immaterial here because the divisor is always positive.
                output = np.einsum('bn,bnd->bd', p, v) > 0
                scores[j, c, 2] += np.all(output == (v[row, y] > 0), axis=1).sum()
    return scores / TEST


def main():
    results, times = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        if not lib.init_keys(seed): raise RuntimeError("non-orthogonal key map")
        train, cases = data(rng)
        models = fit(rng, train)
        identity = np.eye(D, dtype=np.float32)
        _, learned, cpu = models[-1]
        models += [('I',identity,0), ('mix I',identity,0), ('mix fit',learned,cpu),
                   ('32 fit',32*learned,cpu), ('repeat8',np.sqrt(np.float32(8))*identity,0),
                   ('32 I',32*identity,0), ('RS',None,0)]
        results.append(evaluate(models, cases, rng))
        times.append([t for _, _, t in models])
        del train, cases
    mean = np.mean(results, axis=0) * 100
    assert np.all(mean[-2:,:,0] == 100)
    assert np.all(mean[-2:,:,2] == 100)
    print(f'{len(SEEDS)} seeds x {TEST} queries per case. Training rows per query = {N}')
    print('Adam examples or fixed W, mean fit CPU ms, percent top-1 / percent target mass')
    print(f'{"head":>8} {"CPU ms":>8}', *(f'{str(n):>15}' for n in (*SIZES, '128 near', '128 reverse')))
    for (name, _, _), values, fit_s in zip(models, mean, np.mean(times, axis=0)):
        print(f'{name:>8} {1000*fit_s:8.2f}', *(f'{a:7.2f}/{p:7.2f}' for a,p in values[:,:2]))
    print('Percent exact 32-bit value after sign of softmax-weighted bipolar values')
    print(f'{"head":>8}', *(f'{str(n):>10}' for n in (*SIZES, '128 near', '128 reverse')))
    for (name, _, _), values in zip(models, mean):
        print(f'{name:>8}', *(f'{a:10.2f}' for a in values[:,2]))


if __name__ == '__main__':
    main()
