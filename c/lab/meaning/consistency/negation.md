# Does “not” act like one translation?

Take *acceptable* to *unacceptable*. Can the same displacement take
*aware* to *unaware*? This test asks about one operation on the saved
32,768 signs per word. It does not assume that every English word with a
negative prefix is a logical complement.

## A limit that does not depend on the data

If negation cancels when applied twice and $T(x)=x+\delta$, then

$$
x=T(T(x))=x+2\delta.
$$

In real coordinates this forces $\delta=0$. A fixed XOR mask, or a
reflection in a real vector space, can cancel on the second application.
That property alone gives neither operation the meaning of “not”.
The experiment below even allows the translation to work in just one
direction.

## Selection

Of 1,211 GCIDE entries beginning with *not X*, many begin with phrases
like *not capable of*. We require the whole headword to equal a listed
prefix followed by exactly X, with an independent entry for X and at
least one surviving neighbor on each endpoint. [The build](encode.py)
removes links to *not*, direct links in both directions for all 1,211
pairs, and direct links between substrings and longer words containing
them. Other evidence in the definitions is still available. This is one
shared dictionary graph with held-out relation examples.

Reserve all eligible **un-** pairs for testing. Use **in-, im-, il-,
ir-, dis-, non-** for fitting. Scan in alphabetical order, skipping
words already used on either side. This gives 196 test and 293 training
pairs without a shared endpoint. For each pair let x be the base word
and y the prefixed word.

## Results

Set $\delta=\operatorname{mean}_{train}(y-x)$.
A directional success means that y lies farther along this vector than x,
or $(y-x)\cdot\delta>0$. A zero margin earns half credit.

| Check on the 196 held-out pairs | Result |
|---|---:|
| Directional agreement | 77.55% |
| Identify prefixed side by lower graph degree | 89.54% |
| Mean squared Euclidean distance from x to y | 58,898.8 |
| Mean squared Euclidean distance from x + δ to y | 58,993.8 |
| Signs changed after adding δ and rounding | 0 |
| Mean dot product for true pairs | 3,318.6 |
| Mean dot product for all mismatched pairs | 186.9 |

The two members of a pair are related. But shuffling the training
partners leaves δ **exactly unchanged**, because it is just the
difference between two centroids. A direction can distinguish groups
without mapping particular words to their counterparts. In fact, adding
it made squared error 0.161% worse. Its largest absolute coordinate was
0.464, too small to flip any sign.

Even allowing access to all the test answers, the best constant
translation could reduce test error by at most **0.8211%**. To see
this, let d = y − x. Completing the square gives

$$
E\|d-t\|^2 = E\|d\|^2 - \|E d\|^2 + \|t-E d\|^2 .
$$

The reported ceiling is the second term's magnitude divided by the
first, evaluated on the test set. It is an in-sample bound for this loss.

## Matched comparison

Pair each test case, where possible, with another base and prefixed
word. Controls use re-, pre-, co-, sub-, out-, over-, under- or super-,
excluding glosses starting with *not*. Match the length of the prefix,
the three-letter bin of base length, and the powers-of-two bins of
both endpoint degrees. Each control is used once, taking the last
alphabetic unused match. No word overlaps the fitted or test pairs.
160 pairs have a match.

Directional agreement was **75.00%** for these un- cases and **55.62%**
for the controls. The un- margin exceeded the matched control margin
73.75% of the time, counting ties as half. The lower-degree heuristic
scored 88.44% and 86.88% respectively. The code retains some group
information beyond this coarse matching. These controls cannot rule
out lexical family, part of speech, degree within bins or dictionary
writing style. A spelling match also does not guarantee a genuine
morphological boundary. No logical inference follows from the margin.

After building the masked codes, run
`python3 negation.py > negation.txt` from this directory.
[Code](negation.py) · [Measured statistics](negation.txt)

## What if applying it twice cancels exactly?

We then fit two involutions on the same 293 pairs. For XOR, flip each
coordinate that differs in a majority of pairs. This is optimal on the
training set for a single shared mask under Hamming loss. It flipped 684
of 32,768 bits. On the 196 test pairs it **increased** average bit error
from 44.936% for an unchanged base to 45.129%. Even selecting the mask
using the test answers would only reduce error to 44.659%.

For a real-valued reflection, use the plane that bisects the line between
the two training centroids. Error decreased from 58,898.8 to 58,853.3.
Only 0.0001% of output signs changed. Both operations undo themselves.
Neither learned how to negate arbitrary statements from these examples.
