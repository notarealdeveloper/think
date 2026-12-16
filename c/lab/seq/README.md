# What owns the next word?

Someone says “I'd like milk in my coffee.” The **occurrence** owns an exact fact. At this position the next word was *coffee*. The **phrase** owns evidence. At other times the same history might lead to *tea*. Overwriting the earlier value throws away the very thing we want to predict.

[Think on the clock](../race/) compares random and bitwise initialization on Bach chord changes and tests word definitions from Sudocode. Timings include embedding construction.

The simplest change to think is to make `Next` a sparse vector of counters. Give the field an additive write. A single observation updates several overlapping histories. Read them by inheritance, with an explicit allowance for combinations that behave differently from their parts. Then learn which words can substitute for one another by counting their left and right neighbors.

That last step worked well enough that a model using zero gradient steps got close to a small trained transformer on real text. We got the most consistent improvement by combining them.

## Try it

From the repository root on the `think-c` branch, on a little-endian Linux machine with a C99 compiler and Python 3:

```sh
cd c/lab/seq
make check predict
make data
printf 'have been as frivolous\nshe was as\nmr .\n' | ./predict data/austen
./predict data/torah 2 --both
```

[prepare.py](prepare.py) fetches pinned public sources, verifies their Git hashes and writes IDs. Python's standard library is enough. The [interactive program](predict.c) fits from scratch on each launch. It accepts one lower-case, space-separated prefix per line. Separate punctuation with spaces. Missing words become `<unk>`. It prints the top eight of a full probability distribution in parts per million. Add `--calibrate` to learn from the validation split before taking queries. Use `--test` to score the base model, or `--both` to calibrate and score. The optional numeric argument chooses 1–10 role partitions, default 2. The program uses integer arithmetic for training, calibration, prediction and scoring.

For the shortest example see [check.c](check.c). It writes two different outcomes of a single phrase, tests order and checks associative concatenation, suffix inheritance, count invariants and causal memory.

```c
Seq *m = seq_new(vocab_size, 5);
Phrase h = join(left, right);
observe(m, h, COFFEE);
observe(m, h, TEA);
observe(m, h, COFFEE);
calibrate(m);
uint64_t total = predict(m, h, 8, scores);
```

The raw count for coffee is two. The prediction for coffee is the rational number `scores[COFFEE] / total`. Smoothing means that this need not equal two thirds. A new observation affects the scores immediately. Calling `calibrate` refreshes the discount estimates. The separate episode rule is explained below.

## How a sequence learns

1. **Keep the order.** A transient [Phrase](seq.h) retains up to eight IDs. Joining means concatenating and keeping the last eight. Truncation commutes with this operation, so arbitrary bracketing works. [The CLI](predict.c) also represents these positions as typed categorical fields on a think object. No grammatical labels enter the data.
2. **Share a write.** For each occurrence, add one to the sparse continuation coordinate on each suffix up to the order limit, including the empty suffix. Each distinct longer transition also adds one left-context type to its suffix. A trie interns ordered pairs of a prefix and one word. A hash collision cannot merge two distinct strings. Nothing needs a permanent object for the complete sentence.
3. **Read the exception first.** For history h, discount each observed count. Allocate the remaining mass to its shorter suffix. An absent h inherits everything. This is an integer version of interpolated modified Kneser–Ney. Lower levels use distinct preceding contexts. [seq.c](seq.c) falls back to the raw count for a row with no preceding context, so a stand-alone write is visible. The [independent reference](kn.md) uses standard boundary handling. The two differ by under 0.01 perplexity on these test streams.
4. **Share across substitutions.** Each word owns sparse histograms of adjacent words on its left and right. Independently group these histograms ten times by discrete conditional-entropy optimization. Each resulting label is a small enum. Replay the stream in each set of labels and learn the same suffix hierarchy there. The [role model](roles/) predicts a group first, then divides its probability among words using unigram frequencies and lexical evidence one and two positions back. It needs no parse tree. It does use repeated optimization and replay. Only the literal write is a one-pass algorithm.
5. **Remember this telling of the story.** A [temporary memory](episode.c) tracks how often and how recently a candidate appeared in the last 512 positions. It also tracks how many immediately preceding words match the current ending at those earlier occurrences, capped at eight. Matching may inspect eight more tokens to the left of the window. The model never reads ahead. A new split starts with empty temporary memory. Long-term parameters stay fixed during test.

This gives the phrase several possible parents. One is its literal suffix. Others are ordered sequences of word roles. A final source of evidence is local repetition. They describe overlapping observations, so their weights need care. Summing all the counts as if they were independent would double-count the corpus.

## A real example

Austen's training split never had the pair **as frivolous** with a successor. The test passage has **have been as frivolous → as**. The literal model backed off and put 0.64% on *as*. The learned roles put 24.52% on it and ranked it first. A counterexample is **the man of gray → hairs** in the Torah. Literal memory put 40.71% on *hairs*. Roles put 0.32% on it. These examples were chosen after inspection.

Over [all new pairs with three known alphabetic words including the target](roles/transfer.txt), roles improved perplexity in every text but made fewer correct top guesses in every text. Better distributions and better guesses are different objectives.

## The experiment

[Training and evaluation splits](splits.txt) use the first 80%, next 10% and last 10% of *Pride and Prejudice*, Tiny Shakespeare and the first five books of the KJV. We split after rule-based tokenization. The training split determines the vocabulary, with at most 4,095 retained tokens seen twice or more, plus an unknown symbol. It includes punctuation and drops case. Every position after the first in each split counts, giving 57,901 test predictions. There are no boundaries between speakers, sentences or books inside a split. Unknowns constitute 11.7% of Shakespeare test tokens. The logs include a known-target breakdown.

The [transformer](transformer.md) is a one-block, two-head, width-64 causal decoder with 32 tokens of context and tied input/output embeddings. It trains from scratch with Adam and chooses a checkpoint using validation. The literal and role histories use four prior tokens. For the episodic comparison every system gets the same additional window, correction structure and fitting protocol. Learned values differ by model. Only compare perplexities within one column. Lower is better.

| Frozen base distribution | Austen | Shakespeare | Torah |
|---|---:|---:|---:|
| Literal five-gram | 97.38 | 111.91 | 55.65 |
| Ten role partitions alone | 80.56 | 97.57 | 49.94 |
| Literal + roles | 78.82 | 95.58 | 47.38 |
| Transformer | 81.34 | 94.36 | 46.93 |
| Literal + transformer | 74.11 | 88.99 | 40.11 |
| All three | **69.79** | **86.10** | **38.71** |

| With the same episode mechanism | Austen | Shakespeare | Torah |
|---|---:|---:|---:|
| Literal | 91.73 | 89.79 | 41.18 |
| Literal + roles | 74.40 | 77.84 | 36.11 |
| Transformer | 75.76 | 77.45 | 35.34 |
| Literal + transformer | 71.28 | 74.36 | 32.57 |
| All three | **67.23** | **71.64** | **31.61** |

[Base and episodic runs](run.txt) · [Three-way mixture](joint.txt) · [Paired estimates](paired.txt)

The strongest result is the gain from adding roles to an already competitive mixture of literal counts and neural predictions. It survived a [paired circular block bootstrap](paired.py) at 512 and 1,024 tokens per block on all three test streams. The much closer comparison of the gradient-free system to the transformer alone changed direction from book to book. These intervals describe variability within three fixed test passages. They cannot tell us what will happen on other books or across reruns of model selection.

### What the calibration learns

[run.py](run.py) picks mixture weights on validation cross-entropy, in steps of 1% for pairs and 5% for triples. The episode layer fits a separate set of three small tables for each system on that same validation stream. Each table groups predictions into bins. Count the hits in a bin and sum the model's probability in it. Multiply future scores in the bin by **(hits + prior) / (expected + prior)** and renormalize. Fit the next table on the corrected predictions. There is no backpropagation.

- The first table uses log-frequency and log-probability to calibrate reliability even without recent memory.
- The second uses log-frequency, a log count of recent occurrences, and a logarithmic age bucket.
- The third adds longest immediate context match, with four or more grouped together, alongside coarser frequency and probability bins.

The priors are 12, 4 and 3. Gains are clipped to [1/8,64]. The layer uses 12 KiB of integer coefficients and an ephemeral six-byte trace per candidate. The logs show each stage, so you can separate recalibration from genuine use of the prefix. We reused validation for several design choices. The test scores are exploratory. No correction parameters are fitted on test targets.

### Integer C versus reference code

The table above combines a C literal model, a NumPy implementation of role emission using integer C clustering, and, where indicated, a NumPy transformer. The combined score passes through the same integer adjustment layer. [predict.c](predict.c) runs the **entire gradient-free path** in C. It uses a different deterministic random stream for role grouping and a fixed mixture, half literal for two heads or one third literal otherwise. Here are results with calibration included.

| Standalone C | Austen | Shakespeare | Torah |
|---|---:|---:|---:|
| [Two heads](live.txt) | 78.24 | 80.96 | 36.93 |
| [Ten heads](live10.txt) | 74.97 | 78.20 | 36.06 |

The ten-head version took 1.9–4.5 CPU seconds to fit its base and another 21–49 seconds for three validation passes. The transformer took 31–48 CPU seconds to train through its selected checkpoint before evaluation or any optional episode correction. Count tables are costly. The ten-head C model used roughly 97–194 MiB of live arrays, versus roughly 1 MiB of inference weights for this transformer. The ten bytes per word hold the role signature alone. Streaming on CPU and batch evaluation through NumPy also have quite different speed profiles. There was no energy meter. The comparison does not establish a general training, memory or energy advantage.

## Four more tests

- [Initialize the transformer's lookup table from the roles](warm.md). At step 32 the role initializer beat both random and shuffled controls in all 15 paired trials. The gain shrank by epoch three. The role finder had already processed the full training split.
- [Give each nonzero count four bits](compact/). With geometric spacing, test perplexity stayed within 0.5% of full counts. Keeping exact shorter counts in otherwise unused bits and dropping one-off longer contexts saved 48–59% of the packed table. The two interventions were measured separately.
- [Discover a hidden cue and learn when a pair breaks its type rule](probe/). In an artificial language with longer test sequences, a roughly 1.6 KiB predictor got all 45,990 regular unseen combinations and 3,010 familiar exceptions right at the selected density. It missed every independently randomized new exception. The generator and cue assumptions are in the protocol.
- [Inspect the learned categories](roles/neighbors.txt). *Believe*, *know* and *suppose* agree in all ten slots. In the Torah, so do *water* and *sorrow*. Similar contexts need not imply synonymous meanings.

[Prior work](READING.md) connects this to hierarchical language models, distributional semantics, sequence binding and compression.

## Full reproduction

The reference runs used Python 3.12, NumPy 2.3.5, GCC 14.2 and an AMD EPYC 9V74 virtual CPU. From this directory, after `make data`, run these commands in order. The full comparison exports dense probability matrices for independent re-scoring and may use about 7 GB of scratch space. The CLI skips those exports.

```sh
make check predict probes
make control
make compare
make warm compact
make native
python3 run.py --reuse --methods literal+native
for d in austen shake torah; do
    ./predict data/$d 2 --both
    ./predict data/$d 10 --both
done
```

The logs are checked in. The text, intermediate probability arrays and binaries remain local under ignored paths. `make clean` removes compiled targets and leaves the data directory intact.
