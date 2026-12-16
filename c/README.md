# think in C

Give a class a field called `Hour`. Set it to 23. Should that be close to 0?

Depends on whether you meant the time of day or the time you've spent awake.

```c
ThId hour  = th_field(&w, clock, "Hour",  TH_RING, 24);
ThId awake = th_field(&w, human, "Awake", TH_ORD,  24);
```

In the first field, 23 and 0 are neighbors. In the second, they're almost as far apart as possible. Assigning the value writes that geometry straight into the object.

This is a C99 implementation of the object and embedding ideas in [think](https://github.com/notarealdeveloper/think). The library uses integer operations, caller-owned storage and two standard headers, `stdint.h` and `stddef.h`. No heap, floats, training pass, runtime dependencies or global registry.

[Three words make a class](lab/meaning/) writes an entire dictionary into 32,768-bit rows and tests what the resulting geometry says about synonyms, classes and negation.

[Filesystem experiments](lab/) test what happens when these objects initialize transformer token embeddings, how far an integer lookup can go without training, and when a plain hash table wins.

[Sequence experiments](lab/seq/) give each phrase a distribution over next words. Run the integer C predictor or compare it with a small causal transformer.

[Think on the clock](lab/race/) compares random and bitwise initialization on Bach chord changes and tests word definitions from Sudocode. Timings include embedding construction.

## Run it

```sh
git clone --single-branch -b think-c https://github.com/notarealdeveloper/think
cd think/c
make check
```

Or skip make entirely.

```sh
cc -std=c99 -Os -I. think.c examples/one.c -o one
./one
```

[one.c](examples/one.c) stores eight categorical measurements in one machine word. [demo.c](examples/demo.c) adds classes, methods, a diamond, distributed bits, word matching and dates. `make` builds `build/libthink.a`. To vendor the core, take [think.c](think.c), [think.h](think.h), [bits.h](bits.h) and [text.h](text.h).

## A whole object in 64 bits

```c
#include "think.h"
#include <assert.h>

int main(void)
{
    static ThWorld w;
    th_init(&w);
    ThId sample = th_subclass(&w, "Sample", TH_OBJECT);
    ThId channel = th_slots(&w, sample, "Channel", TH_WALSH, 8, 8);
    uint64_t a = 0, b = 0, value;
    for (unsigned i = 0; i < 8; ++i) {
        if (!th_set64(&w, &a, channel+i, i)) return 1;
        if (!th_set64(&w, &b, channel+i, i)) return 1;
    }
    if (!th_set64(&w, &b, channel+3, 7)) return 1;
    if (!th_get64(&w, b, channel+3, &value)) return 1;
    assert(value == 7);
    assert(8 - th_pop(a ^ b) / 4 == 7);
    return 0;
}
```

Each byte holds one of eight Walsh codes. Different codes disagree in exactly four places. A single XOR and population count therefore give the number of changed fields times four. You spend 64 bits on 24 bits of independent information in exchange for that metric and a one-bit error correction option in `th_recover`.

Dense records share a schema. The caller knows the type, initializes every field, and keeps fields entirely inside the first word. These rows have no per-instance metadata. Use `th_get64` and `th_set64` for that case. For 64 independent switches, use 64 one-bit fields.

## An object that knows its type

```c
ThId animal = th_subclass(&w, "Animal", TH_OBJECT);
ThId dog    = th_subclass(&w, "Dog", animal);
ThId age    = th_field(&w, animal, "Age", TH_ORD, 32);
ThObj x = th_new(&w, dog, 42);
ThObj y = th_new(&w, dog, 99);
uint64_t value;

th_set(&w, &x, age, 7);
th_set(&w, &y, age, 8);
th_get(&w, &x, age, &value);  /* 7 */
th_is(&x, animal);             /* 1 */
th_sim(&w, &x, &y);            /* 984 out of 1000 */
```

A `ThObj` is a bit set of ancestor IDs including its own, a field presence mask, and an array of machine words. Those words hold the values themselves. Unassigned coordinates start pseudorandomly from the seed. A missing value is distinct from a stored zero. Random background bits never count towards similarity.

Type and field IDs start at 1. Zero means creation or lookup failed. Check return values in production. Setters return 1 on success and 0 on error. Getters write through their last argument only on success. `th_assign` copies a field from another instance. `th_del` clears it.

- `th_class` merges multiple bases using C3. Inconsistent orders fail without consuming an ID. The world holds the ordered MRO once per class. `th_is` needs just a bit test.
- `th_class_object` returns the class as an object. Type is its own type. `th_metaclass` accepts an explicit metaclass and checks compatibility with the bases.
- `th_default` installs a class default. Instances copy defaults at construction in MRO order. Later changes apply to future instances.
- `th_bind` installs a C method. `th_call` looks it up on every call. `th_method(w, type, name, after)` continues after a given class, like the lookup step of `super`. Pass zero to start at the beginning.
- `th_slots` creates consecutive indexed fields. `th_attr` resolves a name and index in MRO order. Fields with the same name declared by different classes have distinct IDs. Retain the ID to access a specific declaration.

## What counts as close?

| Field | Input | Geometry |
|---|---|---|
| TH_BITS | unsigned, 1–64 bits | fraction of bits that match |
| TH_CAT | unsigned, 1–64 bits | equality |
| TH_SIGNED | signed, 1–64 bits | equality, via th_set_int and th_get_int |
| TH_WALSH | 0–7, eight bits | equality with constant distance between distinct values |
| TH_ORD | 0 through width | one set bit per unit, distance equals absolute difference |
| TH_RING | 0 through width minus one | rotating half-filled mask, distance wraps |
| TH_LEX | th_word output, 60 bits | fraction of occupied positions with matching letters |

`th_sim` gives one vote to the Jaccard similarity of the ancestor sets and one to every field present on either side. A field present on only one side scores zero. Scores use integer arithmetic from 0 to 1000 with truncation. Invalid objects return −1. `th_nearest` scans examples and returns the first best match. To learn a new example, store the object with its label alongside it.

The fast XOR metric in the first example applies to that particular layout. The general score handles missing fields, different types and mixed geometries. Nothing here infers synonyms from spelling.

## Can a field live everywhere at once?

Yes. Before declaring any fields, supply a shared orthonormal basis over GF(2).

```c
static uint64_t keys[64];
th_basis(keys, 42);
th_distribute(&w, keys);
```

The typed API stays the same. One logical bit now lives along a whole 64-bit direction. Reading it takes the parity of the bitwise AND with its key. If that answer needs to change, XOR the key into the word. Every other answer stays put because distinct keys overlap in an even number of bits. [bits.h](bits.h) also exposes these operations directly.

The basis is 512 bytes shared across the world. Dense mixing scrambles raw Hamming distance. Use `th_decode(row, keys)` before the direct XOR comparison. `th_sim` already uses logical coordinates. Use ordinary packed fields when speed matters most.

## Optional pieces

| Header | What it adds |
|---|---|
| [text.h](text.h) | Twelve lowercase letters per word, longer byte strings, sentence tokens and positional similarity. Long text preserves case. Indexing counts bytes. |
| [calendar.h](calendar.h) | Gregorian dates, partial ISO dates, English months, ordinals and weekday computation. Two-digit years map into 1930–2029. |
| [values.h](values.h) | Date, decimal and digit-string constructors using the same typed fields. Digit[0] is the units place. Month and weekday fields are zero-based, decoded dates are one-based. Rebuild a date after editing its year to refresh derived fields. |
| [collections.h](collections.h) | Packed lists of 1–64 bit values or IDs, forward and reverse cursors, sets and ordered dictionaries. |
| [memory.h](memory.h) | Interning and typed links into a caller-owned vocabulary. Links compare by ID. Use the same vocabulary on both sides. |

## Costs and limits

The default world has 32 class slots including 15 built-ins, 64 field IDs, 16 methods and 256 payload bits. Field offsets are global to a world. The date/decimal schema uses 241 bits and 25 IDs. Use separate worlds or raise `TH_WORDS` for larger layouts. Type and field masks limit each world to 64 of each. Configure `TH_WORDS`, `TH_TYPES`, `TH_FIELDS` and `TH_METHODS` consistently across translation units. Use a clean build after changing flags.

On the tested x86-64 ABI a full object takes 48 bytes and a default world takes 6,464 bytes. A world can live in static storage. Names and an optional basis are borrowed and must remain valid and unchanged. All objects in a comparison must share the same schema. Protect concurrent mutations externally.

`th_save` and `th_load` handle little-endian, pointer-free object snapshots of `TH_BYTES` bytes. Recreate the same schema, basis and any linked vocabulary before loading. Schema identity is a caller responsibility. The loader checks ancestry, field ownership and valid encodings. It cannot detect every mismatch between different schemas.

This is a bounded C object system. It implements a subset of Python's class semantics. Arbitrary Python objects, descriptors, gradient training, runtime class mutation of existing instance defaults and whole-interpreter serialization are outside its scope.

## Checks

```sh
make check
make portable
make sanitize
```

The tests exercise every field width and alignment, packed and distributed writes, class metadata, reversed diamonds, missing values, nearest matches, snapshot round trips, the original spelling and date examples, and 400 years of weekdays. Sanitizer builds use GCC-compatible Linux flags. The library itself needs a C99 compiler with exact-width integer types.
