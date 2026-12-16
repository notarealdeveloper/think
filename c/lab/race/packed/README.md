# What happens if the chord vectors stay packed?

The [transformer experiment](../) expands each bit into a trainable number. Here a chord stays in one machine word. The model is a nearest-context memory with integer attention. It has no transformer block, gradients or optimizer.

## Train once, scan on every query

The same 3,141 chords are possible at every step. A piece begins with an empty history. Collapse adjacent equal frames before forming transitions. For each transition in the 229 training pieces, store the last three chord vectors as a key and the next chord ID as its value. Pad short histories on the left with their first chord. This takes 11,859 writes and preserves every observed transition.

For each test prefix, compare its key against every training key. Let d equal four times the Hamming distance of the current chords, plus twice the distance of the preceding chords, plus the distance two steps back. Estimate h, the mean Hamming distance between two training inputs drawn with replacement, from the number of ones in each coordinate. Scaling by h accounts for the fact that sparse piano rolls typically disagree in fewer bits than dense random codes.

Each stored key votes for its own successor. The vote weighs approximately `2^(-16 d / (7 h))`. An integer lookup table interpolates linearly between powers of two, with a floor of one part in 2²⁴. Normalize the votes and mix eight parts of them with one part of the add-half unigram distribution fitted to the same training targets. The bigram control gives one vote for every exact match on the current chord and falls back entirely to the unigram prior for a missing row. It uses the same full scan for simplicity.

The model sees the true prefix when predicting each next change on the 77 test pieces, 4,152 predictions in total. It never adds observations from a test piece. A chord that never appeared as a successor during training can only receive prior mass. This method transfers information between similar inputs. It does little for rare outputs.

## Results after all 229 pieces

| Chord representation | Fit including setup (ms) | Score test set (ms) | Perplexity ↓ | Top one |
|---|---:|---:|---:|---:|
| Random bits | 0.575 | 127.3 | 468.7 | 15.74% |
| Think pitch class and register | 0.851 | 126.8 | 380.4 | 16.50% |
| Think piano keys | 0.676 | 127.2 | 295.7 | 17.70% |
| Shuffled pitch class and register | 0.852 | 127.9 | 698.2 | 12.67% |
| Exact bigram | 0.547 | 82.1 | 678.3 | 13.92% |

Uniform guessing gives 3,141 perplexity and about 0.032% accuracy. Very early in training, a context with few examples can give worse perplexity than uniform guessing. The prior gets only one ninth of the weight even then.

The memory object occupies 345,344 bytes here, including the chord table, keys, values, counters, 449 kernel weights and some spare capacity. Each test query needs another 25,128 bytes for votes. These figures exclude the source data, token dictionary, executable and system overhead. Cheap fitting comes with a cost. Prediction scans the entire memory for each query, so work rises linearly with training set size.

## Reproduce

From this directory with a POSIX C99 compiler and Python 3.10 or later, run the following commands. Skip the first if the parent experiment has already fetched the data.

```sh
python3 ../music.py
cc -std=c99 -Wall -Wextra -Wpedantic -O3 -march=native attention.c ../encode.c ../../../think.c -o attention
python3 fixtures.py | ./attention > raw.csv
python3 check.py
python3 summary.py
```

[Raw measurements](raw.csv) give nanoseconds on a single pinned CPU and Q20 total negative log₂ probability. The timer covers memory clearing, C encoding, piece ordering, writes and kernel updates. Scoring and log computation run separately. Loading the common catalog and sequence IDs, preprocessing, compilation and reporting are excluded. This experiment starts with padded pitch bytes already in memory, unlike the Python transformer harness, which also times building that buffer.

Seeds 19–23 randomize training piece order identically across methods in each pair. They also change random codes and permutations in the two controls. The shuffled control permutes rows separately for chords present in the complete training set and those absent. Method order rotates between runs. Timings are medians on a shared host. Scores use mean hit rate and two raised to the mean loss in bits. The five complete-data scores for each deterministic encoding are identical. [The check](check.py) verifies that invariance and independently reproduces the exact bigram control. CPU times below one millisecond are particularly sensitive to noise.
