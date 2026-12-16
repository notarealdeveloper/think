"""Independent surface boundary labels from SIGMORPHON 2022, Part 1.

These are a subset of the English word task. The original scores canonical
morpheme sequences and includes spelling changes. Here only exact joins are
eligible. We never guess where a boundary lies if the spelling changed.
"""
from hashlib import sha1
from itertools import accumulate
from pathlib import Path
from urllib.request import urlopen

COMMIT = 'ac161e1107e423577e922b05f8c43c6ebad6722a'
BASE = f'https://raw.githubusercontent.com/sigmorphon/2022SegmentationST/{COMMIT}/data/'
CACHE = Path(__file__).resolve().parents[1]/'data'/'morph'
FILES = {
    'dev': ('eng.word.dev.tsv', '45f5103bb07b4b7c33ebe26bde4742de82b124a2'),
    'test': ('eng.word.test.gold.tsv', 'ca1f41bdb745035d85fb8927c751967f3345c424'),
}


def rows(split='test'):
    """Yield (surface, parts, category) for exact lowercase ASCII joins."""
    file, expected = FILES[split]
    path = CACHE/file
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(BASE+file, timeout=90) as f:
            raw = f.read()
    if sha1(b'blob %d\0' % len(raw) + raw).hexdigest() != expected:
        raise ValueError(f'Unexpected Git blob for {file}')
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    for line in raw.decode('utf-8').splitlines():
        w, segmented, category = line.split('\t')
        if not (w.isascii() and w.isalpha() and w.islower()):
            continue
        parts = tuple(segmented.split(' @@'))
        if ''.join(parts) != w or not all(parts):
            continue
        assert (len(parts) == 1) == (category == '000')
        yield w, parts, category


def gold(split='test'):
    """List of (word, tuple of cuts). A cut i separates w[:i] from w[i:]."""
    return [(w, tuple(accumulate(map(len, parts[:-1]))))
            for w, parts, _ in rows(split)]


if __name__ == '__main__':
    for name, n, mono in [('dev', 35585, 5811), ('test', 35951, 5972)]:
        items = gold(name)
        assert len(items) == len(dict(items)) == n
        assert sum(not cuts for w, cuts in items) == mono
        for word, cuts in items:
            assert all(0 < cut < len(word) for cut in cuts)
            assert all(a < b for a, b in zip(cuts, cuts[1:]))
        print(name, n, 'exact concatenations,', mono, 'unsplit')
