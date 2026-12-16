# How much training can a file skip?

**Next experiment** · [What owns the next word?](seq/) tests the same question on held-out English, with sparse phrase memory, learned word roles and a small transformer.

[Think on the clock](race/) compares random and bitwise initialization on Bach chord changes and tests word definitions from Sudocode. Timings include embedding construction.

A file already knows its size, when it changed, and who its parent is. If each file is a token, how much should we expect a network to rediscover?

**The most useful result was a repair.** We trained a tiny transformer to pick the largest, smallest, newest or oldest file. Its training lists had eight files. On lists of 32 new files from a different part of the filesystem, accuracy fell to 62.50%. We counted how many of 512 other, unlabeled files were smaller and how many were older. Substituting those local ranks in the input embeddings raised accuracy to **89.90% on exactly the same questions**, with no change to the trained weights.

The two counts and four constants determine all 64 starting coordinates. The constants give the model a reference scale. Relative rank is a strong prior for this problem. The same trick could erase important information for absolute thresholds.

## The small experiment

[Full transformer protocol, logs, controls and code](init/). Results are mean top-1 accuracy over five seeds on unseen file IDs. Eight updates means 512 labeled lists. All variants use the same transformer and optimizer. The left two columns use eight-file tests.

| Initial file embedding | 8 updates | 256 updates | 256 updates, 32 files |
|---|---:|---:|---:|
| Random signs | 12.07% | 11.84% | 2.77% |
| Exact bits from stat | 50.45% | 83.57% | 59.00% |
| One word of ordinal bits | 80.47% | 93.14% | 77.44% |
| Same word, more resolution at both ends | 84.34% | 94.43% | 86.58% |
| Two ranks with constant coordinates | **91.72%** | **96.70%** | **88.93%** |

The random rows carry no information about unseen files. On **known** file IDs in new lists, the random model reached 69.77% at 256 steps while the anchored model reached 91.45% at eight. The latter took about 20 ms of training CPU time here. At step zero it was unreliable. The task still required learning what the opaque command tokens meant.

We also [hid the four command meanings](init/infer.md) but supplied a C program with four possible comparators. With two demonstrations per command, eliminating inconsistent assignments produced a one-byte dictionary that answered 99,907 of 100,000 queries on unseen 32-file lists. If the commands themselves are known, direct integer comparison solves the problem perfectly.

## The large experiment

[Follow a million parent pointers](route/NOTES.md). Shuffle all the rows. Every row carries its ID, a parent ID, and 32 settings with explicit override flags. Resolve each setting by its nearest definition up the tree. With no training, a repeated lookup and Boolean merge solved all 33,554,432 settings in five rounds on a synthetic tree of depth 29. A 65,536-node chain needed 16 rounds. A real 16,634-entry icons tree with synthetic settings needed three.

The million-row implementation uses a hash index to replace the exact-match attention scan. The dense version was tested at 2,048 nodes. In [one replay](route/jump.csv) the indexed program took 97.8 ms for a million nodes and a conventional memoized walk took 89.7 ms. The interesting part is logarithmic dependency depth. Memoization was faster on this CPU.

[Why soft attention can corrupt a pointer](route/). On 1,536 deliberately crowded queries, a trained head selected the right key every time and **never** copied its entire value. A different encoding of the same IDs fixed every case, then failed on the reverse test. A 64-bit polynomial code gives a proof of exact recovery for a fixed head with up to 4,096 distinct keys. Changing the temperature is simpler if allowed.

## Two reality checks

- [Guess the extension](type/) of 6,096 real files using only the first kilobyte. Across 20 group partitions, fixed rules plus integer class centroids averaged 92.63% macro recall. A linear SVM on the same 64 attributes averaged 93.03%. On the first partition the centroids took 0.094 ms to fit per fold versus 34.599 ms for scikit-learn. Both start with precomputed tokens. Making the tokens dominated the cost of the C pipeline.
- [Multi-query associative recall](recall/) on synthetic data patterned after Zoology. An injective 13-bit code and a fixed causal copy rule answered 276,000 of 276,000 queries across four configurations. An ordinary hash table was also exact and about 98× faster than scanning at length 512. The paper already provides an exact solution.

## Run

```sh
git clone --single-branch -b think-c https://github.com/notarealdeveloper/think
cd think/c/lab
make check             # C only, includes the few-shot command experiment
make tree              # C only, including the million-row case
make recall            # C only, synthetic MQAR
make train             # NumPy, seven initializations × five seeds
make transfer calibrate freeze
make attention         # NumPy plus the C key encoders
```

`make all` runs all of the above. `make types` separately reads system files on the local Linux host and needs scikit-learn and libmagic. Its corpus depends on the machine. `make clean` removes built targets. Rebuilding the included metadata fixtures with [collect.py](collect.py) is optional and overwrites them. It needs sufficiently many distinct pairs on a Debian-style install.

Measured on a Linux AMD EPYC 9V74 VM with GCC 14.2, Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. The C paths use integer operations. The transformer, soft-attention comparison and statistical baselines use floating point. Times are local CPU measurements. There were no power counters available. No energy figures, state-of-the-art claim or conclusion about language-model pretraining follows from these tests.
