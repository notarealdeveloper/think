"""Compare three starting embedding tables in the same word transformer."""
import argparse
from functools import lru_cache
from time import process_time
from hashlib import sha256
import transformer as tf
import numpy as np
from roles.roles import SIZES, cluster


@lru_cache(maxsize=1)
def role_ids(name,v):
    train = np.fromfile(tf.ROOT/name/'train.bin',dtype='<u2')
    return [cluster(train,v,k,k+3) for k in SIZES]


def role_rows(name,reference,seed):
    rng = np.random.default_rng(8801+seed-tf.SEED)
    v,d = reference.shape
    rows = np.zeros_like(reference)
    for k,ids in zip(SIZES,role_ids(name,v)):
        # Random code vectors belong to (slot, label) pairs.
        code = rng.standard_normal((k,d),dtype='f')
        rows += code[ids]
    rows /= np.sqrt(np.float32(len(SIZES)))
    rows -= rows.mean()
    rows *= reference.std()/rows.std()
    rows += reference.mean()
    np.testing.assert_allclose(rows.std(),reference.std(),rtol=1e-6)
    return rows,rows[rng.permutation(v)]


def experiment(name,seed,early):
    folder = tf.ROOT/name
    V = len((folder/'vocab.txt').read_text().splitlines())
    train = np.fromfile(folder/'train.bin',dtype='<u2')
    counts = np.bincount(train,minlength=V)
    ref = tf.initialize(np.random.default_rng(seed),counts)
    start = process_time()
    roles,shuffled = role_rows(name,ref[0],seed)
    print(f'{name} seed={seed} V={V} role_setup_s={process_time()-start:.4f}')
    valid,test = [np.fromfile(folder/(s+'.bin'),dtype='<u2') for s in ('valid','test')]
    trajectories = []
    for kind,init in [('random',ref[0]),('roles',roles),('shuffled',shuffled)]:
        rng = np.random.default_rng(seed)
        w = tf.initialize(rng,counts)
        for a,b in zip(w,ref):
            np.testing.assert_array_equal(a,b)
        w[0][:] = init
        m,v = [[np.zeros_like(p) for p in w] for _ in range(2)]
        step,fit_s = 0,0.
        trajectory = sha256()
        def record(label):
            trajectory.update(repr(rng.bit_generator.state).encode())
            vb,vh = tf.evaluate(w,valid)
            tb,th = tf.evaluate(w,test)
            print(f'{kind:8s} {label:6s} step={step:4d} fit_s={fit_s:7.3f} '
                  f'valid {tf.describe(vb,vh)} test {tf.describe(tb,th)}',flush=True)
        if not early:
            record('start')
        for epoch in (1,2,3):
            start = process_time()
            n = 0
            for x,y in tf.batches(rng,train):
                step += 1
                trajectory.update(x.tobytes())
                _,grads = tf.net(w,x,y,rng)
                n += y.size
                lr = .004 * min(step/60,1.,(600/step)**.5)
                scale = min(1.,1/(sum(float((g*g).sum()) for g in grads)**.5+1e-8))
                for p,g,a,b in zip(w,grads,m,v):
                    g *= scale
                    a *= .9
                    a += .1*g
                    b *= .99
                    b += .01*g*g
                    p -= (lr/(1-.9**step))*a / (np.sqrt(b/(1-.99**step))+1e-8)
                if step==32:
                    fit_s += process_time()-start
                    record('early')
                    if early:
                        break
                    start = process_time()
            if early:
                assert step==32
                break
            assert n==len(train)-1
            fit_s += process_time()-start
            record(f'epoch{epoch}')
        trajectories.append(trajectory.hexdigest())
    assert len(set(trajectories))==1
    print('same batches and generator states',trajectories[0])


if __name__=='__main__':
    tf.check()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--early',action='store_true',help='only step 32, five paired seeds')
    args = parser.parse_args()
    for name in args.names:
        for seed in range(tf.SEED,tf.SEED+(5 if args.early else 1)):
            experiment(name,seed,args.early)
