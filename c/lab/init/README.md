# Teach a transformer four flags to ls

Give the model one opaque command token and eight file tokens in random order. The four commands ask which file would be first under `ls -S`, `ls -Sr`, `ls -t` or `ls -tr`. Only the largest, smallest, newest or oldest matters. We omit ties at the requested extreme. This is a simplified selection problem, with no filename tie breaking or filesystem access inside the model.

From the parent directory run `make train`, then optionally `make freeze transfer calibrate`. For a version using **only integer C**, run `make infer` and read [how to infer the four commands](infer.md).

## Change one thing

Use a trainable input embedding table. Only its starting file rows vary. The command rows, remaining weights, optimizer, batches and test lists are identical within each paired seed. Each file is a single token. This tests the embedding lookup after tokenization. There is no text segmentation.

[encode.c](encode.c) uses think's typed attributes to produce four alternative representations. The encoder writes them side by side for comparison. The model gets **one** representation at a time. The first two fields are file size in bytes and the Unix modification time in whole seconds, each fitting 32 bits on this sample.

- **Random** uses 64 independent signs. **Shuffled** permutes the rank codes across IDs. Both lack usable information about an unseen file.
- **Bits** unpacks the exact stat word as 64 signs. Casting from a bit to a sign maps 0 to −1 and 1 to +1.
- **Ranks** uses 32 bits per field. Let r be how many of 1,024 reference values are strictly smaller. Set the first floor(r/32) bits in that field. Tied values have the same code.
- **Tails** moves those 32 thresholds closer to the extremes. For each odd j from 1 through 31, put a threshold at (j²+1)/2 and another at 1024−(j²+1)/2. It uses the same eight bytes. We tried this after seeing ties in the first run.
- **Two scalars** stores the two counts r in 22 bits. Set x and y to the respective counts divided by 512 minus one. Repeat [x, y, −x, −y] sixteen times.
- **Anchored** uses those same counts. Repeat [x, y, −x, −y, 1, 1, −1, −1] eight times. This was a follow-up control. The constants make magnitude observable even after normalizing a row. For instance, doubling both x and y preserves the direction of the unanchored row. With the constants, the direction changes. We did not isolate the effect of layer normalization from the other changes in input geometry.

The count word uses integer comparisons and can be stored in 4 bytes. A shared reference distribution must also be available to encode new tokens. Our simple encoder scans all reference records per file. Sorting each column once and using a lower bound gives the same count. The network expands **every** input row to 64 float32 values. A compact initializer saves no training RAM in this implementation.

## What happened

[Raw log, per-seed checkpoints and CPU time](results.txt). Mean percent correct on the disjoint test vocabulary. Training lists always have eight files. The last column tests longer lists after 256 updates.

| Starting row | Step 0 | Step 8 | Step 32 | Step 256 | 32 files |
|---|---:|---:|---:|---:|---:|
| Random | 11.17 | 12.07 | 12.91 | 11.84 | 2.77 |
| Shuffled | 12.66 | 11.88 | 12.30 | 12.83 | 3.12 |
| Bits | 11.64 | 50.45 | 70.41 | 83.57 | 59.00 |
| Ranks | 17.03 | 80.47 | 89.36 | 93.14 | 77.44 |
| Tails | 18.89 | 84.34 | 91.72 | 94.43 | 86.58 |
| Two scalars | 17.87 | 73.16 | 85.10 | 92.23 | 47.13 |
| Anchored | 22.46 | 91.72 | 94.61 | 96.70 | 88.93 |

Step zero has large seed variance, particularly for the scalar rows. The model still has to learn what commands mean. The difference between bits and anchored ranks is informative because the exact binary word contains **more** information about a file.

On fresh eight-file lists drawn from the **training vocabulary**, random initialization reached 69.77% after 256 steps. Anchored rows reached 91.45% after eight. On the unseen vocabulary the random model has no way to infer the stat fields. Its near-chance result there is a sanity check.

[Freezing all file rows](frozen.txt) gave 97.27% on new eight-file lists and 88.40% on new 32-file lists for the anchored code at 256 updates. Freezing the raw bits raised 32-file accuracy from 59.00% to 70.92%. The experiment still updates the commands, transformer and readout. It zeros file gradients without optimizing the memory layout.

## What if the machine changes?

We simulated a shift on the same host. Replace the held-out files with 512 documentation files and 512 C headers. Keep the training IDs, initial weights for those IDs, all training batches and test lists for the two transfer runs identical. For the last row only, change how the **held-out token rows** are computed. Count against a separate, unlabeled sample of 256 documentation files and 256 headers. The encoder reads the calibration set twice to keep the denominator at 1,024. Repeating each observation leaves its empirical distribution unchanged.

| Anchored input, 256 updates | 8 files | 32 files |
|---|---:|---:|
| New locale files | 96.70% | 88.93% |
| [Documentation and headers, original reference](transfer.txt) | 82.32% | 62.50% |
| [Same queries, local reference](calibrated.txt) | 96.19% | 89.90% |

The scripts replay the same seeded training to make each log standalone. The reference switch changes no trainable weights and uses no additional supervised steps. All three sets of metadata tuples are disjoint. The untouched raw-bit control stays at 54.55% and 30.78% in both transfer runs. This adaptation assumes that relative order is meaningful and that a representative sample is available. It would change the meaning of an absolute limit like “over 1 MiB.”

## No gradients

If the command meanings are known, score the requested binary field with weights ±2^i and take the largest dot product. Bipolar conversion introduces an irrelevant constant and a common factor of two. The result is ordinary integer comparison and it is exact. [train.py](train.py) checks it on every evaluation set. For eight new locale files, counting the uniform rank bits instead gives 94.59%. For 32 files it gives 77.73%, with a tie for first on 40.31% of lists. Moving thresholds toward the ends cuts ties to 18.05% and lifts the score to 90.49%. All these ties were introduced by compression.

When the commands are unknown but the possible operations are known, [infer.c](infer.c) eliminates inconsistent hypotheses from demonstrations. Eight labeled lists total got 99.907% on 100,000 fresh 32-file queries. Its strong prior reduces the problem to 24 possible command dictionaries. The transformer has no such constraint.

## Protocol

[files.tsv](files.tsv) contains 2,048 distinct stat pairs sampled from /usr/share/locale. The first 1,024 form the training vocabulary. Only these supply the initial reference distributions. [docs.tsv](docs.tsv) and [calibration.tsv](calibration.tsv) are from /usr/share/doc and /usr/include. No paths, file contents, command labels or ranks within a candidate list are supplied as attributes. The four commands occur equally often. We draw uniformly without duplicate IDs in a list, rejecting lists with ties for the correct extreme. Files recur across lists.

[train.py](train.py) implements a width-64 residual transformer with a single 32-dimensional self-attention head, a 64-unit ReLU feed-forward layer, two fixed layer normalizations and a bilinear pointer readout from the command to the files. No positional encoding. It checks finite differences for one large derivative per parameter array, permutation equivariance and unchanged unseen rows. The optimizer is Adam with learning rate 0.003, batches of 64 and 256 updates. Each of five seeds has 1,024 evaluation lists per condition. The log reports population standard deviations across seeds on the same vocabulary split. Results are exploratory. The five seeds vary training and evaluation lists and weights, not the filesystem sample. CPU times exclude data construction, encoding and evaluation.

Related work includes Gorishniy, Rubachev and Babenko's [numerical feature embeddings](https://papers.nips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html) and [WECHSEL](https://aclanthology.org/2022.naacl-main.293/) on initializing new vocabulary rows using outside information. Neither paper reports this experiment.
