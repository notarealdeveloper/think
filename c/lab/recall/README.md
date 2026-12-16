# Can 13 bits do associative recall?

Imagine seeing `fileA inodeB fileC inodeD` followed, much later, by `fileA`. What followed it the first time?

[Zoology](https://arxiv.org/pdf/2312.04927) studies this problem under the name multi-query associative recall (MQAR). Its Proposition 4.3 already gives an analytical attention solution. Section 4.3 reports perfect trained attention performance, and Appendix E describes 100,000 training examples and 3,000 test examples per setting. Here we give a fixed integer program that reaches the task ceiling on fresh synthetic examples. The comparison concerns accuracy and fitting requirements. We did not time the paper's trained transformer.

## Run

From this directory on Linux with GCC or Clang:

```sh
cc -std=c99 -O3 -march=native mqar.c -o mqar
./mqar
```

Use `-DREPEATS=1` for a quicker run. The program exits unsuccessfully if the injective or hash controls miss any answers.

## What the head sees

At position t the query is the current token. Its keys are **all** prior tokens with a successor strictly before t. The values are those successors. This is a one-token shift followed by hard attention. No query mask, pair count, segment boundary or even/odd hint is supplied to the predictor. It emits a prediction at every position. Only the held-out scoring code knows which positions count.

For b-bit codes interpreted as signs, the dot product is b − 2 × popcount(query XOR key). Maximize it, preferring the earliest key on ties. With identical injective query and key encoders, any previous occurrence of the requested ID beats every different ID. The first occurrence is guaranteed to carry the answer by the generator. Nothing needs fitting. The choice to copy a successor, the tie rule and the shared encoding are programmed.

## What happened

All methods below used the same 3,000 sequences at length 512 with 64 pairs and zero filler. See [results.csv](results.csv) for the smaller configurations.

| Query and key codes | Correct / 192,000 | Accuracy |
|---|---:|---:|
| Independent random 64-bit tables | 1,518 | 0.79% |
| Shared random 8-bit table | 151,652 | 78.99% |
| Shared random 13-bit table | 190,473 | 99.20% |
| Shared random 64-bit table | 192,000 | 100% |
| Random permutation of all 13-bit codes | 192,000 | 100% |
| Unmodified 13-bit ID | 192,000 | 100% |
| Open-addressed hash table | 192,000 | 100% |

The **random permutation** is the informative control. Thirteen bits suffice for all 8,192 symbols if we assign each code once. Sampling the same number of bits independently introduces collisions. Raw ID and permutation both answered every one of 276,000 scored queries across the four zero-filler settings. With randomized filler they also answered all 192,000 extra queries. Changing the tie rule to latest reduced the raw ID score there to 98.92%. A real workload where names can be rebound would require a different rule.

At length 512 the raw-ID scan took 430.18 ms and the hash lookup 4.38 ms for the full zero-filler batch, about 98× faster for hashing. Both predict every position. The scan computes a nearest match even when the exact ID is absent. The hash table returns zero on misses. Misses are never scored. For pure equality lookup the hash table wins decisively.

## Protocol

The [official configuration](https://github.com/HazyResearch/zoology/blob/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/experiments/paper_configs/iclr24_zoology_figure2/configs.py) uses (length, pairs) of (64,4), (128,8), (256,16), and lists (512,64) commented out. We enable the last setting too. Following the [generator](https://github.com/HazyResearch/zoology/blob/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/data/multiquery_ar.py), draw distinct keys 1–4095 and distinct values 4096–8191. Write alternating pairs, then place each query once at an even offset in the suffix. Sample offsets without replacement, in key order, with relative probability proportional to the one-based rank raised to −0.99. Fill other tokens with zero or, in the extra stress test, independent random vocabulary IDs.

This is a distribution-level reimplementation. SplitMix64 replaces NumPy and PyTorch RNGs. The fixed-point power-law approximation uses Q26 bisection, with less than 2 × 10⁻⁸ relative weight error over the tested ranks. This is neither an official test split nor a general-purpose language-model submission.

Times are medians of five single-process CPU measurements on an AMD EPYC 9V74 virtual CPU, GCC 14.2. Generation, codebook initialization and scoring are excluded. The common harness uses two 8,192-entry uint64_t tables even for identity to isolate changes to their contents. Identity can be computed directly with no table. Attention uses a 512-entry key scratchpad and the hash control uses 1,024 uint16_t slots. Both can reread the input. The scan is quadratic and hash lookup expected linear in sequence length. No power or energy measurements were available.
