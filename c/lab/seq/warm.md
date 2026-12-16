# Do training-only word roles help a transformer learn faster?

[The test](warm.py) uses the [same decoder](transformer.md) for every condition. A word and its output classifier share one trainable embedding row. Only that table's initialization changes.

1. **Random** uses the original Gaussian table.
2. **Roles** builds ten independent partitions of the training vocabulary with [the neighbor clustering algorithm](roles/roles.py), using requested class counts 48, 64, ..., 192. Assign a random Gaussian vector to each (partition, class) pair. A word gets the sum of its ten vectors divided by the square root of ten. Rescale the whole table to the random baseline's empirical mean and variance. Before the final global adjustment, the expected dot product divided by width equals the fraction of partitions on which two words agree.
3. **Shuffled** reuses those same rows under a random permutation of the vocabulary. It preserves the collection of vectors and breaks their association with the words.

Only training tokens enter the partitions. The transformer then updates each row independently. The train-only unigram output bias is common to all three. A separate random stream builds and shuffles the role vectors. The script verifies identical non-embedding initialization, batches and random generator states across conditions. All three models run for three epochs at one seed. We report fixed checkpoints without choosing winners or stopping based on the test split.

## After 32 optimizer steps

For this follow-up [we repeated the early checkpoint](early.txt) at seeds 19–23. These vary the transformer initialization, dropout and batch order, along with the Gaussian codes and permutation. The partitions and texts stay fixed. Entries are arithmetic means of test perplexity across five paired runs, with population standard deviations. Lower is better.

| Text | Random | Roles | Shuffled | Reduction vs random |
|---|---:|---:|---:|---:|
| Austen | 262.47 ± 1.35 | 224.82 ± 3.83 | 264.32 ± 3.16 | 14.34% |
| Shakespeare | 208.69 ± 3.66 | 187.94 ± 5.67 | 211.85 ± 3.69 | 9.94% |
| Torah | 173.45 ± 2.01 | 150.47 ± 1.28 | 176.44 ± 4.29 | 13.25% |

At this checkpoint the roles beat both controls on validation and test perplexity in all 15 corpus/seed pairs. That's evidence for an initialization advantage on these texts. The five seeds share their text splits.

## Through three epochs

The longer runs use seed 19. Here is test perplexity at three checkpoints, with lower values better. The initialization benefit shrinks as the random baseline learns, and reverses on Shakespeare by the third epoch.

| Text | 32 steps random | 32 steps roles | 1 epoch random | 1 epoch roles | 3 epochs random | 3 epochs roles |
|---|---:|---:|---:|---:|---:|---:|
| Austen | 264.00 | 222.57 | 102.29 | 97.27 | 84.99 | 81.62 |
| Shakespeare | 202.28 | 181.77 | 113.23 | 109.21 | 102.76 | 103.70 |
| Torah | 175.91 | 152.37 | 64.09 | 62.39 | 51.32 | 50.76 |

The role finder has already read **all of the training split** by step zero. On this host, computing the ten role maps and embedding table cost 1.52–3.66 CPU seconds per corpus, longer than 32 optimizer steps. The effect measures learning from a more informative starting point. It does not establish lower total compute or fewer text observations.

## Reproduce

From this directory, with a C99 compiler and NumPy installed, run

```sh
python3 prepare.py
cc -std=c99 -O3 -march=native -fPIC -shared roles/exchange.c -o roles/exchange.so
python3 -u warm.py austen shake torah
python3 -u warm.py --early austen shake torah
```

[The log](warm.txt) reports validation and test losses, perplexity and top-1 accuracy. Each corpus ran in a separate single-thread process. The three processes ran concurrently, so CPU timings can differ from the original transformer run. Setup includes clustering, building the table and constructing the shuffled control. For repeated seeds the role maps are cached after the first run. Training time excludes evaluation and setup. Exact batch ordering is seed-dependent. The random baseline reproduced the main experiment's validation curve through three epochs.
