# Guess an extension from a kilobyte

Hide the name and path. Read up to 1,024 bytes from a regular file. Can a single machine word tell you what kind of file you picked up?

[The C experiment](prefix.c) gives each file 64 Boolean attributes, including metadata signatures, syntax clues, keywords and repeated CSV row widths. The token is a query. Each class has a key comprising four bit masks with weights +12, +3, +1 and −8. Four ANDs and population counts implement its signed dot product. The highest score wins, with ties going to the first label in the table. This is a fixed hard-attention read over 13 labels. There is no contextual transformer in this experiment.

A second variant counts the ones in each column for each class. Divide by that class's size and retain eight fractional bits. A nearest-centroid score is then possible with only integer arithmetic. Combine the two scores by treating four rule points as one unit of squared distance. This hybrid was tried after inspecting the first results. Treat it as exploratory.

## Reproduce

Run `make check` here for a small C-only test covering every label. For the filesystem study, use Linux, a C99 compiler, Python 3 with NumPy and scikit-learn, plus libmagic.so.1 and its database.

```sh
make run
python3 short.py
python3 repeat.py
```

The study reads locally installed, non-symlink regular files under /usr/share, /usr/include and /usr/lib/python3/dist-packages. Changing the machine changes the samples. Hosts with fewer than three distinct source groups in a class need a different corpus. No original file contents are saved. The driver reports a fingerprint over the selected prefixes, labels and fold assignments.

## Results on the test host

[Full log and per-class results](result.txt) · [Shorter prefixes](short.txt)

| Head | File accuracy | Mean recall across classes | Mean recall across text classes |
|---|---:|---:|---:|
| Random 64 bits + centroids | 4.68% | 7.62% | 7.97% |
| Unix libmagic MIME + label mapping | 72.10% | 72.12% | 67.05% |
| Integer centroids | 90.70% | 90.86% | 89.92% |
| Handwritten keys, no fitting | 93.26% | 91.56% | 90.33% |
| Keys + integer centroids | 94.39% | 93.26% | 92.58% |
| Linear SVM on the same 64 bits | 95.44% | 92.21% | 90.80% |
| Linear SVM on character 2–4 grams | 95.36% | 87.88% | 85.80% |

**The ranking depends on the split.** [Repeating the group assignment with seeds 42 through 61](repeat.txt), the hybrid beat the same-token SVM on mean recall in 9 of 20 partitions. Across those partitions it averaged 92.63% mean recall against 93.03% for the SVM, and 94.32% accuracy against 95.94%. The same files recur in all runs, so this measures sensitivity to grouping. The more defensible result is a near tie in mean recall at much lower fitting cost.

On the initial seed 42, the hybrid had the best mean recall. The SVM on the same bits got the most files right. Python accounts for 2,497 of the 6,096 prefixes, so these rankings can differ. JavaScript exposes the effect of hand-specified priors. On 99 JS prefixes the fixed keys got 98.0%, the hybrid 96.0%, and the SVM on those bits 64.6%. The tradeoff ran the other way on C headers. The fixed head misclassified 107 headers as JS. A source file's first kilobyte may be entirely comments.

The fixed head retained 90.60% mean recall with 512 bytes and 75.64% with just 64 bytes. The truncation study used the same file set, so distinct prefixes can become identical upon truncation.

## Cost accounting

- 416 bytes for the fixed keys, 1,716 more for centroid parameters. These exclude code, strings, the shared schema and temporary counters. The SVM's coefficients and intercepts alone take 6,760 bytes on the same tokens and about 22.2 MB for the n-gram model on average.
- CPU time to fit the integer centroids averaged 0.094 ms per fold on precomputed tokens. The SVM took 34.599 ms on precomputed tokens. The n-gram SVM took 9.882 s including feature construction.
- Encoding cost 12.537 µs per file. Fixed scoring added 0.025 µs, hybrid scoring 0.540 µs and SVM scoring 0.363 µs per file. Libmagic's MIME pass took 406.221 µs per prefix. N-gram transformation and SVM scoring together took 1,112.829 µs.
- These are local process CPU timings, excluding filesystem I/O. The C runs use warmed batches and median timings, the scikit-learn runs one fit and prediction per fold. The libmagic run calls the C library once per prefix via Python. Language, batching, compiler and implementation differences all matter. No wattage was measured.

## Protocol and limitations

Extensions supply the labels. The first subdirectory below each root defines a source group. Files immediately inside a root share a group. Skip files shorter than 64 bytes. Collapse identical prefixes within a label and group. Exclude prefixes appearing in different groups or labels. Retain the 64 lowest SHA-256 values per group and label. Assign the resulting 189 groups to three disjoint folds using a seeded class-count balancing search. Every prefix receives exactly one out-of-fold prediction. The fixed head sees no training data. Text-only recall excludes PNG and PDF and keeps all 13 possible predictions.

The SVM uses balanced class weights. The n-gram vectorizer sees the prefix decoded as Latin-1 with scikit-learn's default lowercasing and whitespace handling. Each fold fits its vocabulary and IDF on training data. We also include a default complement Naive Bayes baseline in the log. For libmagic we map each MIME result to the label with the highest fraction of its training examples producing that MIME type, defaulting to the largest class for unseen outputs. A MIME detector has a different objective from extension recovery.

This is a local, closed-set experiment with manually supplied format knowledge. Related templates may recur in different groups. The extension labels can be ambiguous. The head must pick a label even on nonsense. The result measures the value of explicitly telling a model what to notice in this particular setting.
