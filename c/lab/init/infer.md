# Learn a four-command language from examples

```sh
cc -O3 -std=c99 infer.c -o infer
./infer < encoded.tsv
```

Someone renamed the four commands that pick the biggest, smallest, newest and oldest file. Which is which? We already know how to read size and modification time from the token. What we learn is which field each command uses and whether it wants a minimum or maximum.

For each opaque command, start with four bits set. After each demonstration, clear the bit for every comparator under which some other file strictly beats the demonstrated winner. Keep compatible ties. In solo mode take the lowest surviving bit. In joint mode we also know the commands have distinct meanings, so we take the first surviving permutation in packed byte order.

The test draws 25,000 random command permutations. Each episode contains one held-out query per command per list length. Demonstrations always use eight files from the first 1,024 tokens. Test lists use only the other 1,024. Lists have no duplicate IDs or ties at the true winning extreme. Examples reuse files across trials. Counts in [infer.txt](infer.txt) refer to 25,000 maps or 100,000 command queries per row.

| Demos per command | Unique solo selector | Unique complete map | Solo hits on 32 files | Joint hits on 32 files |
|---:|---:|---:|---:|---:|
| 0 | 0% | 0% | 25.820% | 25.425% |
| 1 | 76.440% | 92.172% | 88.725% | 98.145% |
| 2 | 95.891% | 99.620% | 98.165% | 99.907% |
| 4 | 99.824% | 100% | 99.917% | 100% |
| 8 | 100% | 100% | 100% | 100% |

One learned map fits in one byte. A query can be right even if the map is ambiguous because two comparators can pick the same file. This accounts for above-25% accuracy at zero demonstrations. The 100% results are empirical. A run of uninformative examples can still leave ambiguity.

The final two columns of the raw results deliberately discard precision **after** inducing the joint mapping from raw tokens. Each column picks the first tied candidate. On 32-file lists after four demos per command, uniform rank buckets scored 77.920%, tail-weighted buckets 91.124%, and exact integers 100%. All three use the same learned command meanings.

The experiment measures how far prior knowledge can go when the unknown program belongs to a tiny finite set. It would need more hypotheses for tasks such as selecting by file extension or choosing the second-largest file.
