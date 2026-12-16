# What is four bits of evidence worth?

Five 12-bit token IDs use 60 bits. That leaves four bits in a machine word for the strength of a prediction. Zero counts need no record, so the four bits distinguish 16 positive levels. Can a geometric progression keep the useful distinctions?

[pack.py](pack.py) compiles the same unpruned [modified Kneser–Ney counts](../kn.md) as the baseline. [read.c](read.c) uses integer operations to binary-search the sorted records, interpolate all the suffix distributions and return the winning token, the weight of the observed token and the sum of weights. Python uses floats to build codebooks and compute evaluation metrics. Prediction uses no training corpus or full-precision count side table in any packed mode.

## Reproduce

Run from this directory after preparing the corpora and running the five-gram control, which supplies the reference scores.

```sh
(cd .. && python3 kn.py shake austen torah)
cc -std=c99 -O3 -march=native -fPIC -shared read.c -o /tmp/kn_read.so
python3 pack.py /tmp/kn_read.so shake austen torah
```

## Same keys and discounts, different numbers

Test perplexity, lower is better. The [log](compact.txt) includes mean bits, top-1 accuracy and serialized byte counts for every configuration.

| Count representation | Shakespeare | Austen | Torah |
|---|---:|---:|---:|
| Full 16-bit counts | 111.914 | 97.383 | 55.649 |
| Linear, saturate at 16 | 160.500 | 130.498 | 69.470 |
| Linear, span the training range | 128.553 | 111.346 | 62.476 |
| Linear, fit the upper limit | 120.310 | 103.190 | 58.009 |
| Geometric, fit the upper limit | 112.615 | 97.944 | 55.976 |
| Geometric, span the training range | 111.957 | 97.868 | 55.837 |
| Mixed, geometric only at order five | 111.913 | 97.384 | 55.660 |

All four-bit variants preserve counts one through four exactly. For each order separately, the range variants use 12 more intervals from four to the training maximum. Round the equally or geometrically spaced levels to integers, then round counts at arithmetic or geometric midpoints respectively. The fitted variants choose an integer upper limit between 16 and the maximum, minimizing the sum of c log(c/q) + q − c over the order's training records, with original count c and reconstructed count q. Saturation uses min(c,16). Even after fitting both limits, geometric spacing does better here.

The mixed variant exploits unused bits. At orders one through four a 16-bit count still fits alongside the token IDs. At order five it uses the geometric range codebook. This made the loss relative to full counts less than 0.012 perplexity on every dataset. The test says something about storing *counts after observing the corpus*. Rounding the count to the nearest level after every increment could make it stick at a low value. Training used exact counts.

## When does a phrase earn its own record?

Keep all unigram and bigram records. For orders three to five, keep a history's entire continuation table only if the history occurred with a successor at least T times in training. Pruning uses raw history frequency. Discounts and lower-order continuation counts stay fixed. A missing history falls back completely to its suffix.

| Mixed model | T = 1 bytes | T = 2 bytes | T = 2 perplexity | T = 2 top 1 |
|---|---:|---:|---:|---:|
| Shakespeare | 4,854,432 | 2,005,880 | 111.834 | 16.28% |
| Austen | 2,803,208 | 1,170,040 | 98.165 | 19.22% |
| Torah | 2,566,128 | 1,341,112 | 56.316 | 26.39% |

Dropping one-offs saved 48–59% of the packed model. Perplexity changed by −0.07%, +0.80% and +1.18% respectively. The small gain on Shakespeare could be noise. The threshold sweep is exploratory, with no per-book selection.

## Accounting

The serialized model is a native-endian byte string. Its 272-byte header contains mode, vocabulary size, six offsets, twenty fixed-point discount entries and five codebooks of sixteen unsigned 16-bit counts. Each record uses eight bytes in packed modes. Full mode uses eight bytes of key and two bytes of count in parallel arrays. These are explicit formats, not lower bounds on storage. Byte counts exclude token spellings, build workspace, executable and runtime buffers. The dense C reader uses up to 80 KiB of scratch arrays. Its input is a trusted model produced by this compiler.

Discounts and interpolation coefficients have 20 fractional bits. Token weights have 40 fractional bits. Each zero weight is floored to one integer unit before reporting its denominator. The harness checks total mass before normalization to within 0.00001 on every prediction. Full mode must agree with the NumPy reference to within 0.0001 mean bits per token.
