# How much should an exact phrase override its suffix?

[kn.py](kn.py) implements unpruned interpolated modified Kneser–Ney. This is the main statistical control. The count-dependent discounts follow Chen and Goodman, [An Empirical Study of Smoothing Techniques for Language Modeling](https://people.eecs.berkeley.edu/~klein/cs294-5/chen_goodman.pdf) (1998). The script uses NumPy and no trained neural weights.

Run from this directory after preparing the three datasets.

```sh
python3 kn.py shake austen torah
```

## Results

Held-out perplexity, lower is better. All three validation splits favor order five among the orders shown. A five-gram uses the previous four tokens.

| Stream | Unigram | Bigram | Trigram | Five-gram | Five-gram top 1 |
|---|---:|---:|---:|---:|---:|
| Shakespeare | 222.07 | 123.19 | 111.81 | 111.91 | 15.82% |
| Austen | 307.76 | 109.82 | 98.19 | 97.38 | 19.38% |
| Torah | 226.03 | 70.78 | 58.78 | 55.65 | 26.28% |

[Complete log](kn.txt) includes CPU times, array sizes, mean negative log probability in bits, and two test subsets. `new2` counts only positions whose two immediate predecessors never occurred with a successor in the training stream. It excludes the first prediction, which has only one predecessor. Here the five-gram and trigram automatically reduce to the same lower-order model. `known-target` excludes targets mapped to ID zero. All reported distributions include ID zero.

## How it works

For a context h and candidate w, start from the distribution for h without its first token. If h is absent, use that distribution unchanged. Otherwise, let c be the count of (h,w) and C the sum of those counts over all candidates.

```text
p(w | h) = (c − D(c)) / C + α(h) p(w | shorter h)
α(h)     = sum over v of D(count(h,v)) / C
```

At the highest order, use occurrence counts. At every lower order, count how many distinct immediate left neighbors each sequence had. This rewards words that can appear in many contexts. Every context is an exact packed integer key, with no hashing collisions. The unigram distribution adds one pseudo-observation spread uniformly across all IDs. The independent unigram control uses ordinary counts with the same floor.

At each order above one, let nᵢ denote the number of sequences with count i. Set Y = n₁ / (n₁ + 2 n₂). For i = 1, 2, 3 use Dᵢ = i − (i+1) Y nᵢ₊₁ / nᵢ. All counts at least three use D₃. A zero count has discount zero. If a discount is undefined or outside the open interval (0, i), the code falls back to 0.75.

For an exact four-token history seen once in training, the only observed successor gets a direct vote of just 2.14% in Shakespeare, 2.17% in Austen, and 12.15% in the Torah. The rest of the mass comes from the suffix. These are the respective values of 1 − D₁ at order five. They illustrate how a purely statistical learner can grant a phrase very different weight depending on repetition in its corpus.

## Checks and outputs

Training uses only the train split. Evaluation starts a fresh history for validation and test. Every token after the first is scored once using the true preceding tokens in its own split. Evaluation never updates counts. Ties go to the smallest token ID. The script checks a tiny corpus against direct tuple counting and verifies positivity and normalization on every evaluated distribution.

The byte tally includes the model's contiguous arrays of keys, offsets, word IDs and floating-point weights. It excludes interpreter overhead, training scratch space, data and evaluation batches. Timings are local process CPU seconds per fit and evaluation. Evaluation materializes complete distributions in blocks, including normalization checks and exact argmax.

For each dataset the script writes `data/NAME/kn.npz` for the five-gram. The test arrays `bits`, `guess`, `hit` and `new2` align with `test[1:]`. Validation arrays `valid_bits`, `valid_guess` and `valid_hit` align with `valid[1:]`. These are predictions and scores, so any choice of mixture weights belongs on validation alone.
