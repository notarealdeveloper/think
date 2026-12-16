# What can change about coffee?

We start with the combined positional and membership encoding from [Sudocode](../WORDS.md). An object has one 64-bit word. It must keep answering two questions while its trainable embedding helps a transformer predict the next token.

1. **Word[j].** Which of 578 symbols occupies position j of this definition? Undo the positional rotation, then rank candidates by dot product with their original signs. Give ties fractional credit. Uniform guessing gives 0.173%.
2. **Contains[t].** Does a member of the definition score higher by unrotated similarity than a nonmember? Average over nonmembers with half a point for ties, then over distinct headword/member pairs. Exclude the headword itself from the candidates. Chance is 50%.

These fixed queries test whether known facts remain directly readable. They do not evaluate general semantic knowledge. The position and membership writes were compressed together by majority vote and are already lossy before language training. Each corpus tests only words in its training vocabulary, hence a different initial score from the earlier full-dictionary experiment.

## An experiment in four policies

[run.py](run.py) repeats the earlier one-block, width-64 causal transformer on the same chronological text splits, five paired seeds and 512 Adam updates. The C dictionary initializer gives each coordinate a sign. The decoder expands that to ±0.06, uses float32, and shares its embedding matrix with the output softmax. At each checkpoint the two questions read just the current signs. We also evaluate using the real-valued rows. There is no gradient through the sign function.

- **Free** runs the previous next-word experiment unchanged.
- **Fixed** zeros all gradients to dictionary-covered rows. The uncovered rows, transformer and output biases still learn.
- **Sign** trains the same parameters as free. After each update project each covered coordinate back to its original sign with a minimum magnitude of 0.001. Only a single stored sign per coordinate is needed for the constraint. Activations, magnitudes and optimizer state still use floats.
- **Joint** lets every coordinate change. At each step sample 64 known position questions and 64 known member/nonmember pairs with replacement. Add 0.02 times the sum of the two mean losses to the language loss. The first uses 578-way cross-entropy on the rotated dot products scaled by four. The second uses logistic loss on twice the difference between the two unrotated scores. These settings were chosen for this probe. No additional trainable classifier. Each model uses identical batches, dropout draws and starting parameters within a seed. Joint sees repeated supervision on the measured attributes.

[Per-step measurements](train.csv) · [All summaries](results.txt) · [Research and prior work](RELATED.md) · [Coffee-order simulation](gate/)

## What survived?

Each dictionary score gives equal weight to each of three texts and five seeds. Perplexity is two raised to mean held-out loss in bits across five seeds for each text, lower is better. The 57,901 targets are the same for each policy. Read the results as exploratory comparisons on small models.

| After 512 updates | Word[j] top 1 | Membership AUC | Signs changed | Austen | Shakespeare | Torah |
|---|---:|---:|---:|---:|---:|---:|
| Before training | 17.61% | 91.00% | 0% | 346.27 | 244.91 | 251.38 |
| Free | 1.51% | 70.32% | 31.66% | 90.28 | 113.57 | 56.22 |
| Sign | 17.61% | 91.00% | 0% | 90.85 | 113.57 | 56.81 |
| Fixed | 17.61% | 91.00% | 0% | 97.99 | 118.79 | 63.49 |
| Joint | 23.52% | 72.83% | 21.87% | 90.91 | 113.56 | 56.85 |

The sign constraint preserves both bit queries by construction. The interesting number is the cost in prediction. Allowing magnitudes to change costs 0–1.1% in overall perplexity relative to free training, compared with 4.6–12.9% when we freeze the entire covered row. The defined words account for only 8.5–10.0% of targets. Here is perplexity on just those targets using the full set of candidates.

| Policy | Austen | Shakespeare | Torah |
|---|---:|---:|---:|
| Free | 77.27 | 215.69 | 98.28 |
| Sign | 80.49 | 224.45 | 106.03 |
| Fixed | 155.46 | 380.62 | 253.09 |
| Joint | 80.82 | 227.89 | 107.49 |

Here the sign constraint costs 4.1–7.9%. Joint rehearsal improves the position query beyond its initial score but loses ground on membership. Reading the real-valued row directly after joint training gives 59.47% on position and 77.64% on membership. Returning to a 64-bit interface leaves much of that positional information inaccessible to this query.

## Why would the weights move in the first place?

If a word scores as e[w] dot h plus a bias, its contribution from the classifier to the loss gradient is (p[w] − 1{w is correct}) times h. Every candidate with positive probability can receive this signal in a full softmax. A word need not occur in the passage. With tied embeddings, both a lookup and an answer candidate can update the same row. See [Press and Wolf](https://aclanthology.org/E17-2025.pdf).

[separate.py](separate.py) starts each covered word's input and output vectors at the same values, then lets them diverge. Other IDs remain tied. In **twins**, both copies can train. In **stable**, only the output copy can change. **Replay** checks the tied baseline. The twins add one trainable 64-vector per covered type. Report predictions and dictionary retrieval separately on the two copies. [Data](separate.csv)

We also ask if a shared linear change of coordinates could recover the original code. Split the covered headwords into five folds. Learn a centered ridge regression from current float embeddings to their original rows on four folds. Apply it to unseen headwords in the fifth fold, then take signs and use the original getters. The ridge penalty is 0.1 times the mean diagonal of the centered training Gram matrix. These results constrain this particular decoder. They cannot exclude nonlinear or contextual recovery.

| Separate rows | Input Word[j] | Input membership AUC | Input signs changed | Output signs changed | Austen | Shakespeare | Torah |
|---|---:|---:|---:|---:|---:|---:|---:|
| Twins | 2.91% | 74.86% | 25.95% | 29.53% | 90.25 | 113.63 | 56.50 |
| Stable | 17.61% | 91.00% | 0% | 29.53% | 92.66 | 116.18 | 58.69 |

Separating the two trainable rows helps only a little with the position query. For free training, the ridge map raises position accuracy from 1.51% to 1.59%.

## Never say coffee

[absent.py](absent.py) adds all missing dictionary headwords and coffee to the candidate inventory of each model. Replace the four Austen training IDs for coffee by the unknown ID. The other two training streams already lack that token. Coffee has a random initial row because there is no dictionary entry. We show sign changes for coffee separately from retrieval on the hundreds of added headwords that do have definitions. They are absent as training IDs, even if their spellings might have occurred in the raw text before vocabulary filtering.

All added rows get a smoothed frequency prior. They compete on every training step, never occur on either side of any training pair, and receive only the output gradient. The script checks the two gradient paths on the first batch. This deliberately amplifies the phenomenon by exposing unused rows to the softmax. The earlier chord study excluded unseen IDs from its training softmax. [Measurements](absent.csv)

After 512 steps, coffee changed **27.8 of its 64 signs** on average. On the 306, 267 and 316 additional dictionary rows respectively, 44.01% of signs changed. Position retrieval fell from 13.75% to 0.27% and membership AUC from 88.57% to 56.66%. This measures how a classifier can change a shared representation without ever reading the word. The artificial candidate set makes it a stress test.

## Reproduce

First prepare the dictionary and corpora as in [the parent experiment](../WORDS.md). From here, run the following commands with Python 3.12, NumPy 2.3.5 and a C99 compiler.

```sh
make train
make check
make summarize
```

To inspect the saved numbers without downloads or retraining, run `python3 report.py`. The reproduction checks compare the free condition with the prior combined-definition scores at all five checkpoints and with a second run at the final one. The checks also cover the projection, auxiliary derivatives, gradient splitting, frozen signs, and deterministic café logs. Small differences may arise with other math libraries. The stored timings include building the diagnostic codebook and fitting. Concurrent jobs shared the host, and the comparisons here are at equal update counts.

Sources are linked in [the reading notes](RELATED.md). None of the linked papers reports these Sudocode measurements.
