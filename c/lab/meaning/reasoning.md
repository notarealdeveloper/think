# Is a machine alive?

Sudocode defines *living* as *have life*. An association graph can reach
*life* from *tree*, *machine* and *computer* in two steps.

| Headword | Beginning of the recovered definition | Similarity to life after two passes |
|---|---|---:|
| Tree | big living stick made of wood | 2,486 |
| Computer | not living think thing | 4,844 |
| Machine | not living do thing | 6,448 |

The score is the number of agreeing bits minus the number of disagreeing
bits out of 32,768. The two **negated** examples score higher than the
positive one. All three put *living* in exactly the same slot.

## What can we recover?

[reasoning.py](reasoning.py) reads the saved positional vectors. For each
known position, XOR out the role mask and find the nearest of all 728
symbol identities by Hamming distance. The reader knows the row lengths.
It recovered all 95 slots of the 20 rows used here without a tie. The
original token strings enter the equality check after decoding.

I selected the following small diagnostic set by inspecting the dictionary.
Each source mentions its link, the link mentions the endpoint, and the
endpoint is absent from the source definition. These are judgements about
the intended readings in Sudocode. *Cover* means a body covering, and
*lowercase* and *uppercase* denote letters in those cases.

| Endpoint | Supported path through the link | Distractor through the same link |
|---|---|---|
| Animal | Owl and quail via bird | Egyptian writing mentions a bird |
| Cover | Hat, pants and shoe via clothes | Cloth is a material clothes are made from |
| Shape | Lowercase and uppercase via letter | An alphabet is a system of letters |
| Life | Tree via living | Computer and machine explicitly negate living |

One extra contrast holds the source fixed. *Milk* is defined as *cow
juice* and *mom juice*. Following *juice* leads to *liquid*. Following
*cow* leads to *animal*. A substance can come from an animal without
being one.

Compare the source vector directly to the endpoint vector for each path.
In each row compare every supported score to every distractor score.
The original positional similarity favored the supported path in **4 of
10** comparisons. Two passes over the undirected dictionary links favored
it in **6 of 10**. There were no ties. These hand-selected comparisons
share examples and use one seed. They do not estimate performance on
new claims.

## A rule the reader had to supply

Reject a link if every occurrence of that word in the recovered row has
*not* immediately before it. This hand-written rule blocks the computer
and machine paths. All nine supported paths remain open, along with four
of six distractors. In particular, it still lets milk inherit animal.
An open path gives evidence of a connection. It does not license
inheritance on its own.

A synthetic control changes only the order of three tokens. Compare
*living, not dead* with *dead, not living* using the same scratch row
and C encoder. The unordered bundles are identical. **8,150 positional
bits change**, both sequences decode exactly and the rule changes its
answer. No deterministic reader of the unordered vector alone can tell
those cases apart. The positional code retains the distinction,
while interpretation of *not* comes from the supplied rule.

## Reproduce

After [preparing Sudocode](../race/WORDS.md), run from this directory
with NumPy 2 and SciPy installed.

```sh
make packed.so
python3 build.py sudo
python3 reasoning.py
```

The script prints every raw comparison, asserts the links and recovery,
and runs the synthetic control without modifying any stored embeddings.
