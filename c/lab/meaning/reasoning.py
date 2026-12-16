"""Adversarial two-link checks. Hand-labelled probes, no fitting or training."""
from itertools import product
import json

import numpy as np

from build import HERE, bundle, dictionary, ids, random, similarity

# Each side of each contrast has one or more (source, link, endpoint)
# triples. The first side supports the intended reading in the supplied
# glosses. A mention on the second side does not warrant that inference.
def paths(sources, link, endpoint):
    return [(word, link, endpoint) for word in sources.split()]


CASES = [
    (paths('owl quail', 'bird', 'animal'), paths('egyptian', 'bird', 'animal')),
    (paths('hat pants shoe', 'clothes', 'cover'), paths('cloth', 'clothes', 'cover')),
    (paths('lowercase uppercase', 'letter', 'shape'), paths('alphabet', 'letter', 'shape')),
    (paths('tree', 'living', 'life'), paths('computer machine', 'living', 'life')),
    (paths('milk', 'juice', 'liquid'), paths('milk', 'cow', 'animal')),
]


def decode(row, length, role, identity, names):
    """Unbind each position, then search all 728 IDs without access to gold."""
    tokens = []
    for j in range(length):
        probe = row ^ role[j]
        distances = np.bitwise_count(identity ^ probe).sum(axis=1)
        winners = np.flatnonzero(distances == distances.min())
        assert len(winners) == 1, 'ambiguous slot'
        tokens.append(names[winners[0]])
    return tokens


def unblocked(words, link):
    """Explicitly supplied rule. Block a link only if every mention
    has an immediately preceding 'not'. No other scope analysis."""
    return any(t == link and (i == 0 or words[i-1] != 'not')
               for i, t in enumerate(words))


def counterfactual(identity, role, names, ix):
    # Use the same scratch row in both worlds. The word occupying this row
    # never enters the synthetic three-token gloss. All saved rows stay intact.
    i = ix['tree']
    off = ids([0]*(i+1) + [3]*(len(names)-i))
    bags, positions, gates = [], [], []
    for words in [('living', 'not', 'dead'), ('dead', 'not', 'living')]:
        seq = ids([ix[t] for t in words])
        pos = bundle(identity, (off, seq), role=role)[i]
        bags.append(bundle(identity, (off, seq))[i])
        positions.append(pos)
        read = decode(pos, 3, role, identity, names)
        assert tuple(read) == words
        gates.append(unblocked(read, 'living'))
    assert np.array_equal(*bags)
    assert gates == [True, False]
    flips = int(np.bitwise_count(positions[0] ^ positions[1]).sum())
    print('synthetic swap: 0 bag bits and', flips, 'positional bits changed')


def main():
    folder = HERE/'data/sudo-19'
    _, names = json.loads((folder/'names.json').read_text())
    ix = {word: i for i, word in enumerate(names)}
    identity, pos, propagated = [np.load(folder/(name+'.npy'))
                                 for name in ('id', 'position', 'hop2')]
    lengths = {k: len(v) for k, v in dictionary.definitions().items()}
    role = random(max(lengths.values()), 512, 19 ^ 0x624bcfe)
    triples = [p for pair in CASES for group in pair for p in group]
    needed = sorted({w for path in triples for w in path[:2]})
    rows = {w: decode(pos[ix[w]], lengths[w], role, identity, names)
            for w in needed}
    gold = dictionary.definitions()  # audit only, after decoding
    assert all(rows[w] == gold[w] for w in needed)
    print(len(rows), 'rows,', sum(map(len, rows.values())), 'slots recovered')
    lhs = [ix[x] for x, _, _ in triples]
    rhs = [ix[z] for _, _, z in triples]
    scores = {k: dict(zip(triples, similarity(m, lhs, rhs)))
              for k, m in [('position', pos), ('hop2', propagated)]}
    print('path | position dot | hop2 dot | after explicit negation check')
    allowed = set()
    for p in triples:
        x, link, z = p
        assert link in rows[x] and z in rows[link] and z not in rows[x]
        if unblocked(rows[x], link) and unblocked(rows[link], z):
            allowed.add(p)
        print(' -> '.join(p), scores['position'][p], scores['hop2'][p],
              'open' if p in allowed else 'blocked', sep=' | ')
    for k, v in scores.items():
        diffs = [v[a]-v[b] for positive, foil in CASES for a,b in product(positive, foil)]
        print(k, 'preferred', sum(d > 0 for d in diffs), 'of', len(diffs),
              'ties', sum(d == 0 for d in diffs))
    for label, side in [('supported', 0), ('foil', 1)]:
        selected = {p for pair in CASES for p in pair[side]}
        print(label, len(selected), 'paths,', len(selected & allowed), 'open')
    assert ('tree', 'living', 'life') in allowed
    assert ('machine', 'living', 'life') not in allowed
    assert ('computer', 'living', 'life') not in allowed
    assert ('milk', 'cow', 'animal') in allowed  # still a counterexample
    counterfactual(identity, role, names, ix)
    for w in ('tree', 'machine', 'computer', 'living', 'milk', 'juice', 'cow'):
        print(w, '=', *rows[w])


if __name__ == '__main__':
    main()
