# Three words make a class

[When should a string get a meaning of its own?](consistency/) compares all possible cuts, learns fragment operations from consistency and tests the residual against human judgments.

What can we learn by writing definitions into a dictionary of 32,768-bit objects?

The shortest interesting example uses three inputs, **violin, piano, guitar**. Form a new object by taking the bitwise majority. Remove every candidate that is a direct neighbor of any example or shares even one neighbor with it in the filtered dictionary graph. Among 121 eligible words in the demo, **clarinet** comes closest. Its code differs in 15,883 bits. A fair random pair differs in 16,384 on average. This example was chosen after looking at the results.

```c
for (int j = 0; j < 512; ++j)
    concept[j] = (a[j] & b[j]) | ((a[j] ^ b[j]) & c[j]);
```

The dictionary never received any labeled examples of a musical instrument class during encoding. The person choosing the three examples supplies the grouping at query time. The next experiment measures how often that operation works on different words.

## A test on separate words

After exploring depth on BLESS and SimLex, I fixed the centered update at **four rounds** and used [Battig and Montague's human categories](https://cran.r-project.org/web/packages/WordPools/WordPools.pdf) as an independent check. The [sampling and scoring code](replicate.py) selects eight unambiguous, covered words in each of 55 categories, chosen by SHA-256 order. It excludes every headword tested in the other four benchmarks. All words live in the same dictionary. Only the evaluation vocabulary changes.

- Delete every edge between any two of the 440 selected words. Delete incoming links to individual words in category names. Use the same frequency filter as below. Build the embeddings with no access to which words belong together.
- For each anchor, take three other examples of its class and three of one different class. No example may share an immediate graph neighbor with the anchor. The minimum permitted path length is three. The examples can share neighbors with each other.
- Take the majority in each triple and compare Hamming distances to the anchor. Sample one triple pair per eligible anchor and rival category with a fixed seed. Ties split credit. There are 20,784 comparisons over 387 eligible anchors. They reuse words, so they are not 20,784 independent trials.
- A separate nearest-neighbor test considers **every** eligible individual candidate, without any three-example grouping. This leaves 436 anchors with at least one eligible same-class candidate. A third test clusters all 440 words by average linkage using the known number of clusters but no member labels.

| Representation | Closer to own triple | Closest eligible word in same class | Pairwise class AUC on eligible words |
|---|---:|---:|---:|
| Random bits | 49.9% | 1.1% | .506 |
| Ordinary majority, four rounds | 67.2% | 6.8% | .592 |
| Centered bits, four rounds | **84.5%** | **21.7%** | **.785** |
| Four-step walk, uncentered | 71.8% | 10.6% | .623 |
| Four-step walk, centered | 87.2% | 22.2% | .821 |

[Full results](replicate.txt). The centered binary line averages three random codebooks. Triple scores range from 83.9% to 85.1%. The other lines use one fixed run. AUC averages, over anchors, the fraction of same vs different class comparisons ordered correctly. The adjusted Rand index for recovering the complete partition from the centered codes is only about .096. Local class resemblance is much easier than recovering the taxonomy.

The last two controls propagate probability distributions over the 133,834 graph vertices in float32. The centered control subtracts the degree-weighted stationary distribution. Their prototypes sum unit-normalized rows and use cosine. A dense row of that reference is 535,336 bytes, compared with 4,096 bytes per binary row. Sparse and on-demand implementations can trade memory for time. This comparison says the graph and centering carry signal. The binary representation is a compact way to keep much of it.

## What did the dictionary learn?

[Sudocode](../race/WORDS.md) supplies 480 nonempty definitions and 728 unique symbols. We also read [GCIDE](https://github.com/aviaryan/gcide-dictionary-json/tree/d47f769a805c91090ead554a3048e146306a91fd), a Webster-derived dictionary. [The reader](webster.py) keeps all senses, examples and cross references in order. Restricting headwords and tokens to lowercased ASCII letters gives 105,326 defined words, 133,834 symbols and 2,074,153 definition positions. Meanings of polysemous words are merged. No prose corpus, gradients or fitted readout enter the experiment.

In [packed.c](packed.c), the existing C type system writes Word[j] on pages of eight categorical fields. The pages read back to an exact temporary ID tape. [build.py](build.py) checks the tape and indexes it. Every random identity and role is 512 machine words. All bundling, the centering calculation and the main pairwise Hamming comparisons use integer C. Python and SciPy handle preprocessing, graph indexing, statistics and reference models.

1. **Order.** XOR each token's identity with the random mask of its position. Take a majority across the results. Undo the mask for slot j, then find the closest identity in the full symbol inventory. On Sudocode, all 2,564 positions were correct. On a fixed uniform sample of 256 GCIDE positions, 255 were correct. The decoder needs a symbol table, seeds and a length for each definition. Long entries are harder.
2. **Content.** Deduplicate the tokens, remove self-links and remove incoming links to tokens that occur in more than max(8, floor(headwords / 200)) definitions. The bag control bundles those identities. The relational model makes each remaining edge traversable in both directions. A word receives information from words in its own definition and words whose definitions use it.
3. **Reread.** Every round is synchronous. Each neighbor gets one vote. A row of degree d casts floor(sqrt(d)/2) additional votes for its current value. An isolated word keeps its identity. For ordinary majority a bit switches on above half. The initial identity breaks exact ties. The C implementation counts 64 votes at once with bit-sliced integer counters.
4. **Center.** For bit j, let p be the fraction of all votes in the graph with that bit set, accounting for degree and self-votes. Instead of comparing with half of a word's m votes, compare with m times p rounded to the nearest half vote. Break ties as before. No labels or real-valued parameters are involved. A common bit has to clear a higher local threshold.

### Discovery results

[Original and one/two-round controls](results.csv) · [Ordinary rounds 3–8](depths.txt) · [Centered rounds 1–8](center.txt) · [Scoring](measure.py)

For the redacted runs, [audit.py](audit.py) removes 15,192 of 773,625 directed content links before symmetrization. It deletes edges within the union of the evaluation words, treating all answer choices equally, and removes incoming references to category-name tokens and animal trait names. The test sets inform these deletions only. Surface forms, inflections, other synonyms, homonyms and indirect clues can remain. These are tests of information implicit in the source, not discovery of facts independent of it.

| Representation | Synonym choices / 39 | SimLex ρ | Same-class nearest | Same-class nearest without short paths |
|---|---:|---:|---:|---:|
| Position only, complete text | 13 | .012 | 22.6% | 10.2% |
| Content bag, original | 30 | .306 | 62.1% | 3.7% |
| Two ordinary rounds, original | 33 | .408 | 64.1% | 22.5% |
| Four ordinary rounds, redacted | 27.3 | .162 | 59.2% | 11.5% |
| Four centered rounds, redacted | **31** | **.418** | **71.5%** | **42.7%** |

Original rows use seed 19. The last two rows average seeds 19, 20 and 21. The short-path filter applies to the respective content graph. For the positional control this only filters the evaluation pairs. Function words and raw links are still in the positional bits.

- The [TOEFL mirror](evaldata/source.py) has 80 four-way synonym items. Only 39 have exact dictionary entries for the prompt and all four choices. Chance is 9.75 out of 39. Score ties fractionally. This is a coverage-limited subset, not a full TOEFL score.
- [SimLex-999](https://aclanthology.org/J15-4004/) supplies human similarity ratings. Spearman ρ uses 988 covered pairs. The redacted graph leaves 244 pairs without short paths, with centered ρ averaging .429. A constant control is marked 0 in the CSV since it cannot order any pair.
- [BLESS](https://aclanthology.org/W11-2501/) has 195 covered nouns in 17 categories. The harder column leaves 192 eligible anchors in the redacted graph. Uniform choice among their eligible neighbors gives 4.0%. On the original graph the eligible count is 187.
- [Animals with Attributes](https://cvml.ista.ac.at/AwA/) supplies a binary matrix of animal characteristics. Forty names have exact entries. For each of 74 traits with at least four positive and four negative examples, hold out one positive and one negative animal. Score each against the mean similarities of the remaining positive and negative animals. The correct ordering wins 76.2% of comparisons, averaging within trait and then across traits and seeds. The trait examples enter this readout. They do not enter the binary vectors. The rank correlation of the two whole similarity matrices is only .223.

Ordinary majority makes the codes agree more and more. At round eight the average sign cosine between distinct evaluation words is .780, or about 89% matching bits. With centering it is .0034, about 50.2% matching bits. More rounds can still hurt fine distinctions. These are exploratory depths on fixed data.

## Keep both abilities

[dual.py](dual.py) puts 8,192 original position bits and 24,576 centered bits in a **single** 4 KiB row. The Webster semantic half uses the redacted graph. Query each part separately. All Sudocode positions and 233 of 256 sampled Webster positions are recovered. The 24,576 semantic bits alone give 32/39 synonym choices on seed 19. The two halves answer different questions and share no trainable reader. [Output](dual.txt)

[Is a machine alive?](reasoning.md) probes actual Sudocode definitions. The similarity score confuses a thing with its negation. A programmer can read back the word *not* and explicitly veto that inference. Material, metaphor and class membership are still conflated. The distinction between resemblance and entailment survives every experiment here.

## Run it

Use a little-endian Linux host with a C99 compiler, OpenMP, Python 3.12, NumPy 2, SciPy and scikit-learn. Allow about 10 GB of free disk for intermediate arrays. First run the dictionary preparation from [the parent lab](../race/WORDS.md) to populate the Sudocode cache. No music or transformer training is needed.

```sh
cd c/lab/meaning
make reproduce
python3 ask.py webster violin
python3 ask.py sudo computer
python3 demo.py three-words.html
```

The [offline demo](demo.py) uses 152 words from 14 BLESS categories and one seed, with all distances computed locally from the actual stored bits. It includes an illustrative subset of the benchmark and reports the candidate count for each query. Relative ordering of exactly tied demo results is alphabetical. Benchmark ties split credit.

The primary files for each dictionary are object.npy, lengths.npy and names.json in the corresponding data directory. The symbol keys can be regenerated. [ask.py](ask.py) does not read the graph or original definitions. The raw dictionaries, test items and generated arrays stay local. [Pinned inputs](evaldata/source.py) and [the C vs scalar tests](check.py) are included. Full build timings depend on machine and disk. On this shared CPU, a centered update over the complete graph plus extracting the evaluation similarities took about 1.7 seconds with six OpenMP threads.
