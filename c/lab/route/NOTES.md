# A million rows walk up a tree

Given an unordered collection of filesystem entries, find the effective value of 32 Boolean settings at **every** node. A setting takes its nearest definition, starting with the node itself. Think of inheriting per-directory editor preferences. A zero can be an explicit override, so every bit has a separate presence flag.

```sh
cc -std=c99 -O3 -march=native -I../.. jump.c ../../think.c -o jump
./jump icons.txt
```

The icons case uses the directory and file structure of a real installation. The settings are synthetic in **every** case. The optional input is one zero-based parent index per line in topological order, with the root at 0 pointing to itself. The generator computes independent answers bit by bit, assigns opaque 32-bit IDs by a bijection, and shuffles the rows before inference. The kernels receive no paths, depths, topological order or answer labels.

The root defines all 32 settings. Each other node overrides each of the low 31 with probability 1/16. One setting exists only at the root. This forces long-distance retrieval even if frequent overrides take care of all the others. A row counts as correct only if all 32 answers are present and right. Every run also checks that every resolved bit on partially solved rows is correct.

## The program

Each 16-byte token contains two words written through `th_set64`. One contains the node key and the current ancestor query, initially the parent ID. The other holds the 32-bit mask and 32-bit value. The head scores all keys by bipolar dot product, `32 - 2*th_pop(query ^ key)`. The maximum is unique because the parent exists and keys are distinct. Read its state as `y` and update every row `x` simultaneously.

```c
next.up    = y.up;
next.mask  = x.mask | y.mask;
next.value = th_put(y.value, x.mask, x.value);
```

After layer t, a row summarizes the nearest 2^t entries on its path, counting itself. Each layer combines two adjacent segments. A root self-reference makes walking past the end harmless. Stop when every mask is full. The rule is compiled into the head and merge operation, so the supervision budget is zero. This is a tied hard-attention circuit with a hand-written Boolean update. The token coordinates alone cannot solve the problem.

Dense attention costs quadratic work per layer. Because equality is guaranteed to win, an index can resolve all parent pointers just once. Thereafter shuffled row numbers are exact aliases for the keys. This recovers conventional pointer jumping, with linear work per layer. A strong serial baseline uses the same index and memoizes each path from the first known ancestor back to the query. It visits each unresolved node once.

## Observations

| Tree | Rows | Maximum depth | Exact after 1 layer | Exact after 3 | Layers to 100% |
|---|---:|---:|---:|---:|---:|
| Random recursive | 2,048 | 17 | 7 | 1,108 | 5 |
| Icons | 16,634 | 5 | 11 | 16,634 | 3 |
| Chain | 65,536 | 65,535 | 2 | 8 | 16 |
| Random recursive | 1,048,576 | 29 | 11 | 50,009 | 5 |

CPU time in microseconds on an AMD EPYC 9V74 VM, GCC 14.2. Each cell shows the range of two separate runs' medians. Each run uses one warm-up and five measured trials. Timings include setup from packed tokens and any index creation. They exclude input generation, tokenization, allocation, disk reads and verification.

| Tree | Dense | Indexed | Memoized |
|---|---:|---:|---:|
| Small | 13,061–15,926 | 25–46 | 14–29 |
| Icons | — | 168–280 | 126–234 |
| Chain | — | 3,944–6,278 | 1,858–2,733 |
| Million | — | 121,385–171,350 | 100,892–140,471 |

The million-row input occupies 16 MiB. Indexed jumping needs 32 MiB of working arrays, including its result, versus 24 MiB for memoization. The benchmark harness separately retains the oracle and allocates space for both approaches. Dense mode streams scores and was run only at 2,048 rows, where it computes 20,971,520 dot products.

On one CPU core the memoized traversal won. The benefit of the attention formulation here is that the **same rule** can be applied in parallel at every row, with only 16 dependent layers even on the long chain. No parallel wall-time or energy saving is claimed.
