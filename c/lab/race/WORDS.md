# Is a word the name of its definition?

[Sudocode](https://github.com/the-book-of-us/sudocode/tree/b4390e3f7cf1fe66ac8d50e6d7708351a16a1977/usr/share/dict) defines *had* as *have in past*, *made* as *make in past* and *got* as *get in past*. None of these needs a tense tag. The positions of the common words are informative.

[What can change about coffee?](retention/) tests whether a trained word can still answer questions about its own definition.

## What was added

We read 741 Markdown files under usr/share/dict, excluding the alphabet subtree and README. The [parser](dictionary.py) discards the brackets, paths, field labels and punctuation surrounding wiki links. It uses the displayed name if present, lowercases and splits on whitespace. We append multiple senses in source order, including repeated words. Files with the same lowercase basename concatenate in path order. We do not expand definitions recursively. There are 480 distinct headwords with usable links, containing 2,564 positions and 578 distinct component symbols. Empty atomic entries keep their random codes.

[definition.c](definition.c) implements two independent writes. Word[j] is a categorical ID in a paged think object. Contains[id] is a bit in an exact set. Repeating a word adds another position but does not change the set. Both are temporary and exact. For the 64-dimensional model the final step is a **lossy** projection to a single word.

1. Every symbol gets a seeded random 64-bit identity shared across definitions. Underlying component IDs use these initial codes, including when the component has its own definition.
2. For each position j, rotate the component code left by (17j + 1) mod 64. Each sign votes once. Equal symbols in matching positions therefore agree. For membership, use the unrotated code, one vote per distinct symbol.
3. Take a majority in each coordinate, breaking ties with that headword's own identity bit. If a word is missing from the dictionary, leave its initial code alone. Expand each bit to ±0.06. The transformer can change all rows during training.

This particular compression and the choice to give both types of facts equal votes are experimental decisions. Other ways of binding positions could give different results. The C code checks its input bounds. The largest definition here has 34 positions, within the 64-position limit.

## Does the bit pattern remember the definition?

These are readback tests of known facts. No prose, gradients or fitted probe are involved. The scorer gets the symbol codebook and the final 64-bit row. Scores average over five seeds.

| Fields | Word at position, top 1 | Membership AUC |
|---|---:|---:|
| Random ID | 0.18% | 0.500 |
| Word[j] | 35.42% | 0.506 |
| Word[j] + Contains | 15.26% | 0.895 |
| Contains alone | 0.21% | 0.959 |
| Both, shuffled across headwords | 0.40% | 0.511 |

[readback.py](readback.py) undoes a requested rotation and ranks 578 candidate symbols by Hamming distance. Exact ties split credit. This position query covers every slot, with uniform chance of 0.173%. The membership test compares a member to each nonmember of the same definition using unrotated similarity, awarding half credit to ties. It averages across 2,286 distinct headword/member pairs, excluding the headword itself from candidates. This is how often a member outranks a nonmember, not thresholded accuracy. [Log](readback.txt)

Putting the unordered information into the same coordinates made membership easy to read and interfered with order. This effect concerns a fixed readout. A trained decoder could exploit other information.

## Does it help the next word?

[words.py](words.py) fits the same tied, trainable [transformer](../seq/transformer.py) on the [original chronological splits](../seq/README.md). All optimizer settings, batches, dropout masks and unrelated initial rows match within each seed. We varied only the lookup table and used the same five seeds as in the music experiment. This test charges for reading the local dictionary cache, validating and parsing it, building the attributes in C and expanding the signs. Common text preparation, evaluation and saving checkpoints are outside the clock. Every condition fits for 512 updates. These are exploratory results on the same three texts used in earlier work.

| Corpus | Matched types | Covered test targets | Coverage |
|---|---:|---:|---:|
| Austen | 174 / 3,602 | 1,456 / 14,493 | 10.05% |
| Tiny Shakespeare | 213 / 4,096 | 2,145 / 25,359 | 8.46% |
| KJV Torah | 164 / 2,838 | 1,782 / 18,049 | 9.87% |

Test perplexities after 512 updates, computed from mean test bits. The shuffled control permutes the combined rows only among covered vocabulary IDs. It keeps the same starting row distribution. The scores are close enough that the order of the methods changes across seeds or texts.

| Embedding | Austen | Shakespeare | Torah |
|---|---:|---:|---:|
| Random | 90.72 | 113.54 | 56.30 |
| Word[j] | 90.61 | 112.57 | 56.20 |
| Word[j] + Contains | 90.28 | 113.57 | 56.22 |
| Contains alone | 90.54 | 112.91 | 55.92 |
| Both shuffled | 90.96 | 111.96 | 56.21 |

On just the covered **targets** at 512 updates, random vs both scored 77.06 vs 77.27, 216.29 vs 215.69, and 97.61 vs 98.28. When the **previous input** was covered, the corresponding scores were 87.37 vs 86.93, 101.83 vs 100.97 and 34.82 vs 34.58. All use the full vocabulary as candidates. The slightly better scores immediately after defined words are worth checking on independent data. The shuffled version also does better than random on this measure on two books. These small differences give little evidence of a dependable time advantage.

[Per-seed measurements at every checkpoint](words.csv) include losses and first guesses for the full stream and both subsets. [Summary](results.txt) gives the seconds including setup. Unlike the earlier [learned-role initializer](../seq/warm.md), these attributes come entirely from the external dictionary.

## Reproduce

From c/lab/race, with a fresh temporary directory for the source checkout, run

```sh
src=$(mktemp -d)
git clone https://github.com/the-book-of-us/sudocode.git "$src/sudocode"
git -C "$src/sudocode" checkout --detach b4390e3f7cf1fe66ac8d50e6d7708351a16a1977
make dictionary SUDOCODE="$src/sudocode"
make -C ../seq data
make words
```

The pinned files are verified by a checksum of their sorted path/content mapping. Nothing from the dictionary has to be installed system-wide. Only the scripts and measurements are in this repository.
