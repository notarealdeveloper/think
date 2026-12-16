# Can an embedding pay for itself?

Take the same [causal decoder](../seq/transformer.py) and the same batches in the same order. Start the clock **before** building the token embeddings. Does a code that says something about the object beat a random one on the next item in a sequence?

[What can change about coffee?](retention/) tests whether a trained word can still answer questions about its own definition.

The answer depended on the object. For a Bach chord, pitch and register bought a large reduction in loss and the advantage survived an input-only test. For a word in [Sudocode](WORDS.md), encoding the words in its definition bought much less.

## Which chord comes next?

We used the [JSB Chorales quarter-note release](https://github.com/czhuang/JSB-Chorales-dataset/tree/9a7f733ddb4ed91f48da64ac7f0f621c34aadd4d) with the supplied train, validation and test partitions. A token is a sorted tuple of simultaneous pitches, including register. Silence gets its own ID. Identical consecutive frames collapse to one event, so just repeating the last answer always fails. No transition crosses a piece boundary. This exact chord-change task differs from per-note prediction on a piano roll. Its scores should only be compared within the experiment.

[encode.c](encode.c) gives each of four sorted pitches 12 bits on a cycle (TH_RING for pitch mod 12) and four thermometer bits (TH_ORD for floor((pitch−43)/12)). A missing pitch is all zeros. The sorted slots describe what sounded. We have no explicit voice labels, roots, keys or musical transition rules. An alternate 64-bit piano roll sets one bit per sounding pitch. We check that each code distinguishes all 3,141 chords. Fixed-width C integers implement both encodings.

Random bits and both structured codes expand to 64 coordinates of ±0.06. Every such row has the same norm. The shuffled control permutes the pitch/register rows within the seen and held-out vocabularies separately. The Gaussian control uses the decoder's original standard deviation of 0.06. The usual model ties the input and output weights. All other initial parameters, data permutations, dropout draws, optimizer and learning schedule agree within a seed.

## How much time?

[All checkpoints](chords.csv) · [Summary](results.txt) · [Input only](input.csv) · [Frozen](frozen.csv)

For each seed and budget, take the last completed checkpoint at or before that time. No interpolation or looking ahead. Perplexity is 2 raised to the mean test loss in bits. Lower is better. The next two columns are exact top-one accuracy. The charted trajectories extend into overfitting.

| Budget | Random perplexity | Think perplexity | Random top 1 | Think top 1 |
|---:|---:|---:|---:|---:|
| 0.10 s | 1295.83 | 1203.96 | 1.50% | 1.97% |
| 0.50 s | 1182.08 | 686.61 | 2.50% | 4.40% |
| 1 s | 993.57 | 396.10 | 4.56% | 8.06% |
| 2 s | 538.07 | 222.33 | 11.50% | 14.24% |
| 3 s | 528.46 | 236.05 | 14.24% | 15.67% |
| 5 s | 968.69 | 384.99 | 14.88% | 15.89% |

Building and expanding all the chord codes took 2.08 ms on average versus 0.24 ms for random bits. Total step-zero times were 2.84 and 1.05 ms. The difference was much less than one update. At step zero, think started ahead on three seeds. It was ahead on all five by update two, and on all five at 100 ms. We did not measure a precise crossover time. At equal work of 90 updates, mean test perplexity was 215.3 for think and 499.3 for random.

### Pick a checkpoint without using test scores

For each condition choose a single update count minimizing mean validation bits across seeds. Report the corresponding test metrics. Times are means to reach that checkpoint. Finding it required running further and doing separate evaluations.

| Initializer | Steps | Seconds | Perplexity | Top 1 | Top 5 |
|---|---:|---:|---:|---:|---:|
| Random bits | 120 | 2.48 | 465.86 | 13.90% | 28.05% |
| Random Gaussian | 120 | 2.44 | 441.15 | 14.13% | 28.05% |
| Shuffled pitch/register | 120 | 2.44 | 518.22 | 13.24% | 26.82% |
| Piano roll | 90 | 1.84 | 264.59 | 13.40% | 29.46% |
| Pitch/register | 90 | 1.88 | 215.26 | 14.51% | 31.18% |
| Random, input only | 90 | 2.01 | 533.54 | 13.16% | 25.95% |
| Pitch/register, input only | 90 | 1.92 | 331.54 | 14.61% | 30.31% |
| Random, frozen | 180 | 4.24 | 970.88 | 6.82% | 14.95% |
| Pitch/register, frozen | 960 | 21.75 | 163.93 | 14.28% | 32.07% |

- **Input only.** Untie the input from the classifier. Initialize the classifier identically with independent random bits in both arms. Both tables are trainable. Compare only within this pair because the parameter count increases. The difference here can be attributed to the input rows.
- **Frozen.** Hold the shared embedding constant. The rest of the transformer still trains. The best structured result came at the last checkpoint, so it is unclear when its minimum arrives. The strong performance is consistent with regularization in a small sample. We did not isolate the mechanism. This follow-up extended the original 300-step probe to 960. Frozen runs still compute gradients, then zero the embedding gradient before clipping.
- **All integer.** The decoder above uses float32 to train and evaluate after C initialization. Freezing preserves single-bit values as expanded signs. A separate [integer C attention memory](packed/) keeps every code in one machine word from start to finish. Its best top-one result was 17.70%, with 295.7 perplexity. Fitting is extremely cheap because it keeps every example and scans them for each prediction. This is a different model.

## Experimental details

- [music.py](music.py) pins and verifies the source. No complete duplicates after collapsing and normalizing transposition. We dropped two of 76 validation pieces (zero-based 33 and 51) with long training overlaps. All 229 training pieces and 77 test pieces stayed. Short passages can recur. One shared catalog includes the 2,420 training chords and 721 additional types drawn from both held-out catalogs. This assumes the allowed target inventory is known. Its extra rows are generated and timed up front, excluded from both training inputs and softmax, and checked unchanged. The train-count output prior uses add-half smoothing.
- Evaluation scores each of 4,152 test changes with one to 32 real previous tokens. It normalizes over **all** 3,141 candidates. No test update. Of 459 targets absent from training, none was a first guess at the selected checkpoints. In the input-only experiment the average loss for those targets actually increased from 16.30 to 17.21 bits. Aggregate gains cannot be read as reliable zero-shot generation. Top-five credits a token if fewer than five candidates outrank it.
- Each epoch covers all 11,859 training transitions in 472 nonoverlapping blocks of at most 32 transitions. Terminal padding has masked loss. Batch size 16, 30 steps per epoch, Adam, one 64-dimensional block, two heads. [race.py](race.py) checks the masked gradients, separate classifier and per-piece scorer against the original decoder. The original unmasked interface remains available.
- Single-thread NumPy 2.3.5, Python 3.12, GCC 14.2, AMD EPYC 9V74 VM. Separate CPU affinities for parallel jobs on a shared host. Within each seed the order rotates across methods. Clocks use perf_counter_ns. Timing includes marshaling the chord tuples for C, schema creation, packing, expansion, network initialization, optimizer state, shuffling, forward, backward and updates. Common data loading and tokenization, library warm-up, copying snapshots, scoring those snapshots and reports are outside the clock. CPU contention varied. Timings are local observations, not hardware-independent speed estimates. No power measurement. Five paired seeds (20–24) vary initialization and training order on one music split.

## Run it

From this directory, on little-endian Linux with a C99 compiler and NumPy, run

```sh
make check
python3 race.py 20 --modes random think --steps 120 --out data/smoke
make chords
make packed
```

The default reproduction runs seeds sequentially. Use the commands in [Makefile](Makefile) with taskset on separate cores to parallelize. After also following the [word instructions](WORDS.md), run `make scores` to regenerate the four CSVs and summarize them. Run `python3 scores.py` to summarize the published CSVs without any training or downloads.
