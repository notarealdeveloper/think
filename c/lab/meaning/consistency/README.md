# When does a string deserve a meaning of its own?

In the dictionary, *ass* has a definition. *Assimilate* has one too. *Imilate* has no entry. The equation

    meaning(imilate) = meaning(assimilate) − meaning(ass)

can always make that particular split look perfect. What happens when we remove *assimilate* from the evidence for *imilate*? Here the number of independent examples of a known base taking that ending is **zero**. We mark the operation unsupported. This tells us neither that *ass* is compositional nor that it owns the discrepancy. One equation cannot localize the error.

## Two representations of a span

**Spelling.** Each byte has a seeded 32,768-bit fingerprint. A span consists of its length and a fingerprint. Concatenate with

    (n, x) ⋆ (m, y) = (n + m, x XOR rotate(y, n))

This is associative because rotation distributes over XOR and the rotations add. It is order-sensitive. Every bracketing gives the same answer, so every substring can be addressed before anyone picks a tokenization. The keys can collide. The rotation has period 32,768. Keep exact bytes when testing identity. [C operation](spans.c) · [All spans](spans.py) · [Examples](spans.txt)

**Meaning.** For a string with dictionary evidence, take its [four-round centered Think code](../). We use a common graph and remove direct links both ways between every pair in a substring relationship, all links involving *not*, and direct links between a headword and the second word of a definition beginning *not X*. This removes 34,772 of 773,625 directed links. It is deliberately harsh. 5,641 defined words become isolated and retain random identity bits. Indirect evidence, including related words and alternate glosses, remains. [Build](encode.py)

The spelling chart does not require word boundaries. The semantic evidence here still comes from a dictionary of word entries. A phrase like *not living* has a span key but no independent entry in this dictionary. A future model could collect evidence for every recurring span in raw text. Learning a complete language directly from bytes remains open.

## Three experiments

### 1. Can people tell when a compound means more than its parts?

We asked how well independent human ratings agree with each of two measures. For bipolar unit-length codes W, A and B, compute the **angular gap** 1 − cos(W, A+B) and the **squared residual** ||W − A − B||². All three needed dot products come from Hamming distance. Report Spearman correlation of *agreement* (negative gap or negative error) with perceived transparency.

[LADEC](https://doi.org/10.3758/s13428-019-01282-6) asks people about compound meanings and how much each constituent retains its meaning. [The loader](transparency.py) keeps the 8,109 uniquely parsed lowercase exact joins with all three ratings. GCIDE has independent entries for the whole and both parts in 3,165 cases. No human scores are used for fitting.

| Code | Angular agreement ρ | Negative squared residual ρ |
|---|---:|---:|
| Random identities | −.002 | .003 |
| Ordered definition slots | .010 | .018 |
| Centered semantics with ordinary links | .231 | .215 |
| Centered semantics with substring links removed | .169 | .105 |

On the last row, resampling by second constituent gives a 95% interval of .118 to .221 for angular agreement. The corresponding fifths of agreement have mean transparency ratings of 53.9, 56.3, 59.9, 61.2 and 61.8 out of 100. The signal is modest. *Sunrise* and *honeymoon* go in the expected directions. *Blackboard* is an expensive mistake. The dictionary puts its composition at the 4th percentile of agreement although the human rating is 78.7.

The published LADEC table includes [SNAUT cosine distances](https://link.springer.com/article/10.3758/s13428-019-01282-6) for each pair in 2,526 of our triples. Convert each distance d to 1 − d and use (cos(W,A)+cos(W,B))/sqrt(2+2cos(A,B)). The same comparison gives .299 for SNAUT, .219 for the ordinary Think graph and .180 with substring links removed. The average of SNAUT and redacted Think ranks gives .308. This is an exploratory combination. There was no fresh validation of that mixture.

As a post-hoc memory exercise, we could afford independent state for 316 compounds. Choosing the largest angular gaps captures 43 of the 316 compounds with the lowest human transparency scores. Random allocation expects 31.55. Squared error captures 35. This is a weak prioritization heuristic. It does not establish a gain in downstream utility.

[Analysis](compounds.py) · [Numerical results](compounds.txt)

### 2. Can we learn a fragment from consistency alone?

Hold the whole-word observations fixed. Otherwise setting every semantic vector to zero makes a squared composition loss vanish. For every possible nonempty prefix or suffix f with an independently observed base b of at least two letters, fit a shared operation across **all** qualifying dictionary words. Segmentation labels are never required to fit.

    minimize Σ ||H(whole) − H(base) − delta[f,side]||²
    delta[f,side] = mean(H(whole) − H(base))

A second operator is a bit mask that flips any coordinate disagreeing in more than half the training pairs. This exactly minimizes Hamming loss for a shared XOR. A fit requires three witnesses. Both forms can be computed with integer sufficient statistics. The analysis evaluates distances using NumPy.

Independently, [SIGMORPHON 2022](https://github.com/sigmorphon/2022SegmentationST/tree/ac161e1107e423577e922b05f8c43c6ebad6722a) supplies annotated surface boundaries. We use 6,063 GCIDE-covered words among 35,951 lowercase alphabetic English test words that are exact concatenations of their annotated parts. All 6,063 are excluded from operator training, on either end of a pair. Their definitions still provide independent whole-word codes. No parsing decisions are fitted on the labels.

For the same fragment, same side and same base length, compare a true boundary with an accidental cut. How often does the true one have lower residual, counting ties as half? We found 294 mixed groups with 1,660 oriented cases and 2,609 comparisons, reusing cases. This is a diagnostic subset. It is not the official segmentation metric.

| Measure | Prefix | Suffix | Pooled | Equal weight per oriented fragment |
|---|---:|---:|---:|---:|
| Compare to unchanged base | 59.1% | 70.3% | 67.2% | 63.8% |
| Fitted translation | 67.5% | 71.4% | 70.3% | 64.4% |
| Fitted XOR | 61.3% | 70.2% | 67.7% | 64.8% |

The translation advantage nearly disappears when fragments receive equal weight. A fragment can also participate in a perfectly grammatical but nonliteral construction. A genuine boundary and a transparent meaning are different facts.

[Labels](gold.py) · [Consistency solver](cuts.py) · [Results](cuts.txt)

### 3. Can the same operation express negation?

[Negation study](negation.md). A constant translation loses all information about which examples were paired with which. Shuffling partners does not change a difference of means. A reflection and an XOR mask can both cancel on the second application. Neither was sufficient for logical negation here.

## A design consequence

Let C be the meaning proposed by a particular parse, H an independent observation and r a possible private correction. A useful objective is

    minimize (n / 2) ||H − C − r||² + λ ||r||₂

where n describes effective independent evidence. The solution is zero for n||H−C|| ≤ λ. Otherwise it is (1 − λ/(n||H−C||)) times (H−C). This is group soft-thresholding. It charges for opening a private vector and shrinks poorly supported estimates. It is a proposed extension. The experiments above examine the signal that would trigger such a write. They do not determine λ. Multiple plausible parses should share evidence without counting the same occurrence repeatedly.

## Related work and reproduction

- [Reddy, McCarthy and Manandhar](https://aclanthology.org/I11-1024/) compare observed compounds with composed representations.
- [Bosc and Vincent](https://aclanthology.org/D18-1181/) enforce consistency between embeddings and encoded definitions alongside reconstruction.
- [Cotterell and Schütze](https://aclanthology.org/Q18-1003/) use semantic coherence to choose segmentations. [Buckman and Neubig](https://aclanthology.org/Q18-1036/) keep multiple granularities in a lattice.
- [Hashimoto and Tsuruoka](https://aclanthology.org/P16-1020/) learn how to mix composed and phrase-specific vectors.

After the [parent build](../), run from this directory.

```sh
make run
python3 spans.py assimilate butterfly 'not living'
```

The first run fetches and verifies the independent rating and boundary files. Allow about 1.2 GB of additional scratch space. The spelling routine is integer C. Exact graph construction uses the same integer C kernels as the parent experiment. Continuous displacements, correlations, reflections and statistical controls use Python and NumPy.
