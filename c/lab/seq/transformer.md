# A small causal transformer as a control

[transformer.py](transformer.py) trains a word-level language model from scratch on the same tokens the integer models see. This is a small CPU baseline. Its scores say little about models pretrained on billions of tokens.

## Reproduce

From this directory, use Python 3 and NumPy.

```sh
python3 prepare.py
python3 -u transformer.py austen shake torah
```

The reference run uses one CPU thread and a fresh seed of 19 per corpus. [The log](transformer.txt) records the full learning curves. The script saves `data/<name>/transformer.npz` with `bits` (test loss per token in bits), `hit` (whether the top prediction matched the target), `valid_bits` and `valid_hit`. Each element j predicts token j+1 from the preceding tokens, starting at the first token of that split. To combine models, average the **probabilities** assigned to each true token, then compute the negative log. Averaging losses does something different. The hit indicators alone cannot give top-1 accuracy of a mixture.

Use `python3 -u transformer.py --save-prob austen shake torah` to rerun with complete per-position predictions for mixture or cache experiments. The selected checkpoint scores each split again after the timed evaluation. The script checks normalization and reproduces the original target losses and hit indicators. Each `transformer_valid.npy` and `transformer_test.npy` contains float32 probabilities, shape (tokens − 1, vocabulary size). Column k is token ID k in the train-only dictionary, and row j predicts token j+1. All six files together take about 1.66 GB. The reference timings exclude the optional export.

## Test results

| Corpus | Parameters | Chosen epoch | Bits per token | Perplexity | Top 1 | Fit CPU seconds through chosen epoch |
|---|---:|---:|---:|---:|---:|---:|
| Austen | 271,058 | 7 | 6.345871 | 81.339 | 20.120% | 31.207 |
| Shakespeare | 303,168 | 5 | 6.560102 | 94.360 | 16.712% | 46.817 |
| Torah | 221,398 | 10 | 5.552547 | 46.934 | 26.999% | 48.031 |

The Torah model reached the preset epoch limit with its best validation score. More training might still help. The timing column omits the validation passes and extra training used to choose a checkpoint. Including those costs gives 43.940, 75.288 and 53.636 CPU seconds respectively. The run used Python 3.12.16 and NumPy 2.3.5.

## What gets learned

One width-64 block has two causal attention heads with 32 channels each, a 128-unit ReLU feed-forward layer, residual connections, fixed layer normalization before both sublayers, and final normalization. The two heads have learnable relative position biases over 32 lags. One starts with a preference for nearby tokens and one starts flat. For lag d the initial biases are −d/2 and 0.

A learned projection sends the final state through the transpose of the trainable word embedding table, followed by a trainable per-token bias and a full-vocabulary softmax. To give the baseline a strong start the bias begins at the log of the smoothed training unigram probabilities, adding half a count per token. No validation or test targets enter these counts.

Training uses float32, next-token cross entropy, a global gradient norm cap of 1, Adam with betas 0.9 and 0.99, and 12% dropout on the input, attention output and feed-forward hidden activations. At update t the learning rate is 0.004 times the smallest of 1, t/60 and the square root of 600/t.

## Evaluation

Every training transition appears once per epoch. A random offset shifts the 32-token chunk boundaries between epochs. Full chunks are shuffled and batched in groups of 16. The short leading and trailing fragments each get their own step when present. During evaluation each prediction uses the preceding 32 tokens or the full available prefix if shorter. Runs keep stream order across newlines, with no context carried from one split to another. The model never updates on validation or test.

Select the epoch with the lowest validation bits per token. Stop at ten epochs or two consecutive epochs without a new minimum. Then score the test set once. Every token after the first counts, including punctuation and the shared unknown symbol. Perplexity is two raised to mean bits per token. Before training, the implementation checks finite differences for the largest absolute gradient in each parameter array, the causal mask against recomputed prefixes, unit probability mass, chunk coverage and sliding-window indexing.

CPU times use Python's process clock. `best_fit_s` counts setup and optimizer training through the winning checkpoint. `total_fit_s` includes the additional training spent on early stopping. `val_s` includes validation and checkpoint copies. `test_s` is one offline batched scoring pass. Input loading and saved-file I/O are excluded. Model bytes count only the inference parameters, excluding the token dictionary, optimizer state and temporary arrays. Timings depend on NumPy, BLAS and the host CPU.
