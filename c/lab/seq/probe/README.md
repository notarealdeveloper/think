# What does a new pair inherit?

A controlled next-token task. There are two reasons to remember a sentence. It tells you what its individual words can do, and sometimes it tells you a fact about a combination that no amount of substituting similar words could have predicted.

```sh
cc -O3 -std=c99 -Wall -Wextra probe.c -o probe
./probe
```

[probe.c](probe.c) uses C99 and [think's integer bit operations](../../../bits.h). It generates and scores 20 deterministic synthetic worlds at each training density. [results.txt](results.txt) contains raw counts. Every output column after the trial count is a **number of hits**. The reverse-sensitive set is a subset of new regular pairs.

## The hidden language

Each prefix contains eight shuffled pairs of the form marker, word, followed by a final word y. All tokens are opaque. The word following one particular marker is x. The learner observes the prefix followed by one of eight completion symbols. We score that last prediction only. The learner has to discover which marker matters, which words are substitutable, what the ordered pair of word types predicts and when that rule fails.

The generator assigns 64 words to eight balanced types. The ordinary completion depends on the ordered types of x and y by a randomly relabeled Latin square. Draw three independent permutations of eight symbols. Permute the left and right types separately, add modulo eight, then permute the result. Each row and column uses each completion once. Independently for about 10% of ordered lexical pairs, replace that answer with a fixed random *different* answer. These are the idioms.

We hold out x,y and y,x together. Each training pair gets three examples with fresh distractors. At test we insert 64 additional irrelevant marker-word pairs before y. The prefixes grow from 17 to 145 tokens. A familiar idiom at test has a new surface context. A held-out pair has never supplied the target relationship, although its words may have appeared together as distractors. No test updates.

## What gets written

1. For every candidate cue m in the prefix, count completions by (m, following word, last word). Choose the cue with the highest fraction of agreeing pairs of observations within cells. Break ties by support.
2. Each word now has a sparse signature of its partners and winning completions, separately in left and right roles. Intersect the bit sets and popcount them. Connect two words if at least five role-partner positions agree and at least two thirds of overlapping positions agree. Connected components become the learned types. The learner receives neither type labels nor a required number of types.
3. Pool completion histograms under each ordered type pair. Give a lexical pair its own answer only if there are at least two observations and its mode disagrees with the inherited mode.
4. Freeze the model to bytes. `next()` scans for the last matching cue, reads the types and returns an eight-component vector of integer weights. It uses add-one smoothing on the family histogram or three votes for a stored exception. Divide by the sum for probabilities. Empty type cells fall back to one vote for the last word’s most frequent completion. The test checks the compact model’s winner against the full predictor. We measure top-1 accuracy here. Those weights are not calibrated confidence estimates.

The algorithm assumes a cue immediately precedes the first argument, the second argument ends the prefix, and words play both roles. It has the eight-symbol answer vocabulary and uses the fixed overlap thresholds above. The generator is deliberately friendly to substitution. This is a test of an inductive bias on an artificial language.

## When does inheritance kick in?

| Fraction of pairs supplied in expectation | Exact type partitions out of 20 | New regular hits | Accuracy |
|---|---:|---:|---:|
| 1/8 | 0 | 13,856 / 64,610 | 21.45% |
| 2/8 | 10 | 55,008 / 55,465 | 99.18% |
| 3/8 | 20 | 45,990 / 45,990 | 100% |
| 4/8 | 20 | 36,983 / 36,983 | 100% |

Every run found the cue. The density change affects the number of shared partners available to infer types. The exact threshold is specific to this generator and the matching criterion.

At **3/8**, the full model got 45,990 / 51,087 on all held-out pairs, or **90.02%**. Breaking that down separates what was learnable from what required direct experience.

| Test | Results |
|---|---|
| New regular pairs | Literal hard backoff through five-grams got 10.58%. Exact skip-pair lookup with last-word fallback got 8.47%. Randomly permuting which words receive which types at inference got 12.38%. Inheritance got 100%. |
| Order matters | Of 30,366 regular held-outs with a regular reverse and a different reverse answer, swapping the model’s argument order lost every one. |
| Familiar idioms | The type rule got 0 / 3,010. Retaining the 3,010 exceptions restored all of them. Exact skip-pair lookup also got them all. |
| New idioms | Inheritance got 0 / 5,097. The generator explicitly excludes the ordinary answer. The replacement is independent of the related words. |
| Extra misleading cue | Appending a second copy of the learned marker with a random word reduced new regular accuracy to 12.47%. Training had no duplicate cues. |

The compact model averaged **1,621.5 bytes** per world at 3/8. It stores a 146-byte header and maps, 64 histograms of eight 16-bit counts each, and three bytes per exception. This excludes code, working space and the external token dictionary. Training uses dense scratch tables for simplicity. The cue statistics alone use about 11.4 MiB with four-byte counters. At 1/8 the model itself grew to 42,626 bytes on average as the graph split into many tiny types.
