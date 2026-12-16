# Who owns the next word?

Suppose the corpus contains **I’d like milk in my coffee**. The occurrence owns the fact that *coffee* came next. A reusable history such as *milk in my* owns evidence about how often different words follow it. A word such as *milk* can also accumulate evidence about words three places ahead of it. These are three views of the same observation. Treating them as independent observations would count evidence several times.

That distinction suggests two operations. Write a fact once on the occurrence. Add evidence to a distribution on every reusable object the occurrence instantiates. Reading `Next` then requires a rule for how much to trust each object.

## How much should a phrase inherit?

1. [Yee Whye Teh, 2006, §3](https://aclanthology.org/P06-1124.pdf) gives a particularly literal answer. Each history has a probability distribution over next words. Its parent drops the earliest word. The child can specialize while borrowing strength from the parent. An approximation to inference in this hierarchical Pitman–Yor model gives interpolated Kneser–Ney smoothing.

2. [Joshua Goodman, 2001](https://www2.denizyuret.com/bib/goodman/goodman2001.pdf) is the practical starting point. Consider *New York*. Thousands of occurrences after *New* provide a different kind of evidence from thousands of distinct words before *York*. Kneser–Ney uses the diversity of preceding contexts in its lower-order estimates. Goodman also tests skip patterns, word classes and a temporary cache of recent continuations. In any cache experiment, score the next word **before** writing it.

3. [Cleary and Witten, 1984](https://doi.org/10.1109/TCOM.1984.1096090) introduced prediction by partial matching. A compressor can first try a long history and reserve probability for an escape to a shorter one. The number of bits needed for the next symbol gives a direct test of the prediction.

4. [Willems, Shtarkov and Tjalkens, 1995](https://www.cs.cmu.edu/~aarti/Class/10704_Fall16/CTW.pdf) ask whether splitting a context helps enough to justify the extra detail. Context-tree weighting recursively mixes predictions from stopping here and continuing into subtrees. The original result concerns binary sources with bounded memory. It suggests a way to let phrases earn their own parameters.

## Can the word vector itself remember order?

5. [Jones and Mewhort, 2007, pp. 8–9 of the PDF](https://cseweb.ucsd.edu/~gary/PAPER-SUGGESTIONS/jones-mewhort-psych-rev-2007.pdf) describe BEAGLE. Replace a word with a placeholder, bind the surrounding ordered chunks by convolution and add the results to the word’s memory. This lets a sentence leave traces in the words that participated in it.

6. [Sahlgren, Holst and Kanerva, 2008](https://ri.diva-portal.org/smash/get/diva2:1042478/FULLTEXT01.pdf) give the sparse alternative. Assign each word a handful of signed coordinates. Rotate these by the relative position and add them to the focus word’s vector. Opposite directions use inverse rotations. A similarity score still needs a probability model before it can be evaluated by log loss.

7. [Quiroz Mercado, Barrón Fernández and Ramírez Salinas, 2017, §4](https://www.rcs.cic.ipn.mx/2017_138/Sequence%20Prediction%20with%20Hyperdimensional%20Computing.pdf) associate a symbol’s binary vector with a representation of several future symbols. Recent symbols can then vote on the immediate successor. They test retrieval from stored random sequences. Predicting new prose adds a generalization problem.

## Does every phrase need its own stored vector?

8. [Liu and colleagues, 2024](https://arxiv.org/abs/2401.17377) use a suffix array to answer continuation queries for arbitrary context lengths directly from an indexed corpus. Their Infini-gram experiments also combine retrieved probabilities with neural predictions. The index trades storage of explicit phrase parameters for storage of the text and access paths into it.

We [shuffled each word’s ten labels as a unit](roles/shuffle.py) among words of similar frequency and refit the role model. The literal word stream stayed fixed. The [new pairs](roles/shuffle.txt) were harder to predict in all three texts than they were with the [learned assignments](roles/roles.txt).
