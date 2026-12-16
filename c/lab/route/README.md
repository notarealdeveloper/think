# Read the pointer, then follow it

[The large filesystem experiment](NOTES.md) propagates 32 inherited settings through every entry of a shuffled tree. [jump.csv](jump.csv) is a complete additional run. Start with `make tree` in the parent directory. All its inference code is integer C.

This page isolates one operation in that circuit. If the model reads a parent pointer through **soft** attention, will the bits of the next address survive? Run `make attention` for [the experiment](learn.py) and compare [the log](attention.txt).

## When perfect accuracy loses the entire message

Train a bilinear head to find a query among 16 distinct 32-bit addresses. Each bit becomes a sign. Scores are q W kᵀ / √32. We fit the 32×32 matrix W with Adam on 262,144 random lookups. Test addresses are disjoint from training. Every row carries a fresh random 32-bit value. For each query we measure which row scored highest, its fraction of softmax mass, and whether all 32 signs of the weighted average reproduce its value. Training uses the row index, never the random payload.

Each column below gives **whole-value** accuracy over 3 seeds × 512 queries. The near case contains the target, all 32 one-bit neighbors and 95 other keys. The reverse case constructs neighbors *in the mixed basis*, maps them back, and uses the same target position. This is a deliberately difficult test of the code, not a sample from a measured distribution of inode numbers.

| Head | Random 4096 | Near 128 | Reverse 128 |
|---|---:|---:|---:|
| Learned | 100% | 0% | 100% |
| Same W, change both address embeddings | 100% | 100% | 0% |
| Identity, no training | 22.59% | 0% | 100% |
| Repeat raw bits 8 times, identity | 100% | 0% | 100% |
| Multiply learned logits by 32 | 100% | 100% | 100% |
| Multiply identity logits by 32 | 100% | 100% | 100% |
| Polynomial code, identity | 100% | 100% | 100% |

The learned head won **every argmax** in the near case. The target received only 7.34% of the mass on average. It copied 0 of 1,536 values exactly. Keep W, temperature, width, positions and values fixed. Apply the same invertible linear map over GF(2) to query and key bits. In this sample the target mass rose to 99.89% and every copy worked. The reverse case makes the same trick fail. Any bijection on 32-bit strings merely relocates the neighborhoods. Orthogonality over GF(2) in [keys.c](keys.c) makes inversion easy. It does not preserve Hamming distance.

## A stronger guarantee for one machine word

The most straightforward fix for exact equality is to use the winning row. If soft attention is required and the temperature is under our control, even an untrained identity head with 32× logits suffices here. A one-bit difference then gives a logit gap of at least 64/√32, greater than log(4095).

What if the standard scale and ±1 coordinates are fixed? We can give **every** distinct pair of addresses a large separating margin with an error-correcting code.

1. Split the ID into eight nibbles. Use them as coefficients of a degree-at-most-seven polynomial over GF(16), with field modulus x⁴+x+1.
2. Evaluate it at all 16 elements. The 16 outputs fit in one 64-bit word. Distinct polynomials agree at most seven times because their nonzero difference has at most seven roots.
3. Interpret each nibble as the index of a length-16 Walsh row. The 256 virtual signs have dot product 16 per agreeing nibble and zero per differing nibble. Dividing by √256 leaves **the number of agreeing nibbles**. XOR, shifts, OR and popcount compute it directly from the two words.

The matching logit is 16. Every other logit is at most 7. With a present target among at most 4,096 unique keys, its softmax mass is at least

```text
1 / (1 + 4095 exp(−9)) ≈ 0.664
```

That is more than one half. Even if every other row votes against every correct bit, taking the sign recovers the complete bipolar payload in exact arithmetic. The comparison with eight repetitions uses the same virtual dimension and standard scale. The polynomial code trades extra bits and an encoding step for a margin. The precomputed polynomial lookup table uses 8 KiB and the optional invertible mixer another 4 KiB. The C code computes integer logits. Only the experimental softmax, training and measurement harness use floats.

The guarantee assumes a shared encoder, identity projections, a unique match, bounded table size and sign decoding. It does not establish a guarantee for the trained matrix, other transformer layers or missing keys. The million-node tree uses ordinary exact indexed reads.
