# Words can inherit from several families at once

How can a reader know what follows **have been as frivolous** without seeing **as frivolous** during training?

In the held-out ending of *Pride and Prejudice*, the next word is **as**. The exact five-gram backed off to the final word, guessed *manner* and gave the correct word 0.64%. The role model gave *as* 24.52% and ranked it first. In Shakespeare, *and yet as heavy* led to a similar result. These are [selected examples](transfer.txt). The average results include every prediction, including the embarrassing ones.

## What is stored?

Each training word starts with ten arbitrary small integers. Each integer names a group. The ten slots correspond to separate partitions with 48, 64, …, 192 possible groups. The ID is categorical. Two words in groups 6 and 7 have no special relation merely because those numbers are close.

For each word, count the immediate neighbor to its left and to its right in separate bins. Those sparse histograms are the only observations used to update the group assignments. Repeatedly remove one word's entire histogram from its current group. Choose the group that best compresses the histogram and put it there. Stop on stability or after 16 sweeps. In [exchange.c](exchange.c) the score of a partition is

    sum over groups g of [sum over directed neighbors f of Q(n_gf) − Q(n_g)]
    Q(n) = n log₂ n,  Q(0) = 0.

This is a discrete optimization of empirical conditional entropy. A Q16 log table computed with shifts and integer squaring lets the inner loop use only additions, subtractions and comparisons. Each move must improve the integer score. There is no guarantee of a globally optimal assignment.

A word's ten resulting labels fit in ten bytes. Equivalently these are ten active slots among 1,200 possible one-hot coordinates. [neighbors.py](neighbors.py) counts matching coordinates. Here are some of the nearest words from [the full printout](neighbors.txt), using the NumPy random starts.

| Word | Neighbors | Matching slots |
|---|---|---|
| Austen's *Elizabeth* | Jane, Lydia, Charlotte, Kitty, Mary, Maria | 9/10 |
| Austen's *believe* | know, think, consider, suppose, feel, imagine | 10/10 |
| Austen's *said* | replied, cried, added, observed, exclaimed, complimented | 10/10 |
| Torah's *Abraham* | Jacob, Joseph, Isaac, Esau, Abram, Laban | 10/10 |
| Torah's *seven* | three, six, eight, nine | 10, 10, 9, 9 |
| Shakespeare's *know* | perceive, understand, say, think | 10, 10, 9, 9 |

There are many false friends. *Mr* and *noon* agree in all ten slots in Austen, and *water* and *sorrow* do the same in the Torah. Distributional similarity captures positions a word can occupy. It does not guarantee shared meaning.

## How does Next work?

For each of the ten partitions, translate the training stream to group IDs. Fit an interpolated [five-gram](../kn.md) on those IDs. At inference, the four most recent words' IDs give a distribution over the group of the next word. An exact phrase can be completely new while several of its group patterns have appeared many times.

To divide a group's probability among its words, begin with each word's frequency within the group. First refine it using the word two positions back, then the immediately preceding word. For each cue and each candidate word w in group g, use

    P_new(w | g) = [C(cue, w) + a(1 + D) P_old(w | g)] / [N + a(1 + D)].

C counts training pairs at the selected lag, N sums those counts over the group and D counts distinct successors in the group. Use a=6 at lag two and a=2 at lag one. An absent cue passes the distribution through unchanged. Multiply by the predicted group probability and average across partitions. Every candidate is scored. At prediction time only the prefix and training statistics are available. Models are frozen during validation and test.

## Results

Held-out perplexity, lower is better. The first column is the [literal five-gram](../kn.txt). The random control uses the same ten initial partitions, class language models and lexical cues as the NumPy version, skipping the exchange step. The C version uses the same recipe with different random starts, rounding and discounts at stream boundaries.

| Corpus | Literal | Random groups | Learned, NumPy 10 | Integer C 2 | Integer C 10 |
|---|---:|---:|---:|---:|---:|
| Austen | 97.38 | 111.73 | 80.56 | 88.33 | 81.02 |
| Shakespeare | 111.91 | 118.52 | 97.57 | 104.69 | 97.53 |
| Torah | 55.65 | 62.98 | 49.94 | 54.17 | 49.87 |

A [second control](shuffle.py) shuffles entire ten-label signatures among words in the same frequency range (2–3, 4–7, 8–15, and so on). It then refits the class sequences and within-class word distributions with the new assignments. The [shuffled model](shuffle.txt) scored 110.06, 119.42 and 65.13 on the three test splits. On all novel pairs, including punctuation and unknowns, it scored 127.58, 136.62 and 92.58 versus 81.05, 97.33 and 58.66 with the learned assignments. One fixed shuffle per corpus suggests that knowing a word's approximate frequency alone leaves out something important about its neighbors.

We used the validation blocks to explore group counts, neighbor vocabulary cutoffs, lexical smoothing strengths, cue positions and ensemble sizes. After selecting the ten-partition recipe, we scored the held-out blocks. The native implementation and its two-partition cost comparison came afterward. These results are from one split per corpus and one ensemble per implementation.

What happens if the two most recent word IDs never appeared together with a successor in training? In the table below all three tokens, including the target, must also be known alphabetic words. The predictor still scores the full vocabulary. The subset is selected only while reporting.

| Corpus | Positions | Literal perplexity | Learned NumPy perplexity | Literal top 1 | Learned top 1 |
|---|---:|---:|---:|---:|---:|
| Austen | 1,978 | 184.88 | 141.71 | 12.84% | 12.44% |
| Shakespeare | 2,217 | 321.73 | 247.38 | 7.31% | 5.95% |
| Torah | 1,831 | 110.33 | 90.65 | 17.15% | 15.35% |

The model consistently put more probability on the correct word in the geometric mean while picking fewer winners in this subset. The groups help most when the application cares about a distribution over alternatives.

## Reproduce

Run [prepare.py](../prepare.py) in the parent directory. The C implementation expects consecutive little-endian 16-bit IDs and every ID between zero and the training maximum to have occurred. Work from this directory.

```sh
cc -std=c99 -O3 native.c exchange.c ../seq.c -o native
for d in austen shake torah; do ./native ../data/$d 2 --matrix; done
python3 verify.py
for d in austen shake torah; do ./native ../data/$d 10; done
```

[native.c](native.c) uses integer arithmetic throughout training, inference and logging. With no head count it runs the 64- and 128-group partitions. Increasing the count adds partitions from 48 through 192, skipping those first two. The optional matrix export consumes about 1.54 GiB across all six splits and overwrites native_valid.bin and native_test.bin in each data directory. Each file holds one row of V little-endian uint32 scores for every token except the first. Divide by the row sum. In [verification](verify.txt), all scores were positive and total mass differed from 2²⁸ by less than five parts per million. The C log gives mean loss in Q16 bits. Read it as `perplexity ≈ 2 ** (mean_bits_Q16 / 65536)`.

| Corpus | 2 heads fit CPU s | 2 heads MiB | 10 heads fit CPU s | 10 heads MiB |
|---|---:|---:|---:|---:|
| Austen | 0.56 | 16.8 | 3.92 | 112.9 |
| Shakespeare | 0.69 | 33.2 | 6.05 | 161.4 |
| Torah | 0.36 | 16.6 | 2.47 | 80.7 |

The ten-byte representation is only part of the model. Most memory goes to sparse sequence rows and hash capacity. Sizes above include the allocated model arrays, excluding temporary training storage and evaluation output. CPU times are individual runs. [Two-head logs](native.txt) include matrix writing in evaluation. [Ten-head logs](native10.txt) omit export. No power measurement.

The research implementation uses C for clustering and NumPy floating point for language modeling and scoring. Run the following after generating the parent five-gram scores with `python3 kn.py shake austen torah` from the parent directory.

```sh
cc -O3 -std=c99 -shared -fPIC exchange.c -o exchange.so
python3 roles.py --final --all
python3 neighbors.py
python3 transfer.py
python3 shuffle.py
```

[roles.py](roles.py) compares sparse inference against a direct dense count implementation and checks normalization of every distribution. It saves per-token bits, predictions and hits in roles.npz. Add `--matrix` for full float32 distributions. [Log](roles.txt) includes CPU times, top-1 accuracy and the wider unseen-pair subset before alphabetic filtering. The logged runs used separate processes per corpus with matrix export enabled.
