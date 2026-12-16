"""Independent semantic labels for evaluation after embedding the dictionary.

The raw benchmarks stay in the ignored data directory. Never feed these
labels to the encoder. The URLs below point to exact public GitHub mirrors.
"""
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1]/'data'
FILES = {
    'BLESS.txt': (
        '2d5a56da8205c9543b60105b2ae873ca677e7a8d',
        'https://raw.githubusercontent.com/nguyenkh/HyperVec/878d7b39f2953ed0567d61ca5d45c0163ba7078c/datasets_classification/BLESS.txt'),
    'SimLex-999.txt': (
        'b642f3abe39c9ff1c9d6f942c917e47fd6c3801d',
        'https://raw.githubusercontent.com/nmrksic/counter-fitting/8cf3cf4db1074f2f80ecf728e6af68347c3b3d02/linguistic_constraints/SimLex-999.txt'),
    'bless.csv': (
        '01b0b9fac9eb10439594fb7610a465bf7544fe2d',
        'https://raw.githubusercontent.com/vecto-ai/word-benchmarks/9b61d0e067e2e68af22160d09450f82d9544cd70/word-categorization/monolingual/en/bless.csv'),
    'EN-TOEFL-80.txt': (
        '53e92227f56921ac36b1ff39427013e61e1e2210',
        'https://raw.githubusercontent.com/dodgejesse/WordVectorsWithSemantics/6fd6592a4bd768d42ae29197f3a0db7c1b1ecca7/corpora/EN-TOEFL-80.txt'),
    'bless-relations.csv': (
        '3793771b868a78d26e1e8fbe4df9433828567206',
        'https://raw.githubusercontent.com/vecto-ai/word-benchmarks/9b61d0e067e2e68af22160d09450f82d9544cd70/semantic-relation/monolingual/en/bless.csv'),
    'battig.csv': (
        '7f8a3103308d24ec99ff808a25f3b40204f9dfd5',
        'https://raw.githubusercontent.com/vecto-ai/word-benchmarks/9b61d0e067e2e68af22160d09450f82d9544cd70/word-categorization/monolingual/en/battig.csv'),
}


def read(name):
    digest, url = FILES[name]
    path = DATA/name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as f:
            raw = f.read()
    if hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest() != digest:
        raise ValueError(f'Unexpected Git blob for {name}')
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw.decode('utf-8').splitlines()


def simlex():
    """SimLex-999. POS is N, V or A. Scores are human similarity, not association."""
    rows = csv.DictReader(read('SimLex-999.txt'), delimiter='\t')
    out = [(r['word1'].lower(), r['word2'].lower(), r['POS'], float(r['SimLex999']))
           for r in rows]
    assert len(out) == 999 and {t for _, _, t, _ in out} == {'N', 'V', 'A'}
    return out


def categories():
    """BLESS concepts with original category names. Drop blank separators."""
    rows = csv.DictReader(read('bless.csv'))
    out = {r['word'].lower(): r['category'] for r in rows if r['word']}
    assert len(out) == 200 and len(set(out.values())) == 17
    return out


def tagged():
    """BLESS with part-of-speech matched controls. Lowercase and deduplicate.

    Compare event with random-v, attri with random-j, and the three other
    positive relations with random-n. Strip only the final tag, so hyphens
    within lexical items remain. The 26,554 original rows give 26,539
    distinct triples after case folding.
    """
    pos = {'attri': 'j', 'event': 'v', 'coord': 'n', 'mero': 'n', 'hyper': 'n',
           'random-j': 'j', 'random-n': 'n', 'random-v': 'v'}
    out = {}
    for line in read('BLESS.txt'):
        x, _, rel, y = line.split('\t')
        assert x.endswith('-n') and y.endswith('-' + pos[rel])
        out[x[:-2].lower(), y[:-2].lower(), rel] = None
    assert len(out) == 26539
    return list(out)


def relations():
    """BLESS triples. This version has no POS tags on the two words.

    Keep only labeled rows. Count each distinct lexical triple once after
    POS stripping in the source, retaining the original order. The random
    class pools negatives from several parts of speech.
    """
    rows = csv.DictReader(read('bless-relations.csv'))
    unique = dict.fromkeys((r['word1'], r['word2'], r['relation'])
                           for r in rows if r['relation'] != '?')
    assert len(unique) == 26310
    return list(unique)


def toefl():
    """TOEFL-80. Each tuple has query, correct answer, then 3 distractors.

    Always split credit on tied scores. Taking the first maximum would
    systematically favor the answer in this mirror.
    """
    out = [tuple(line.split(' | ')) for line in read('EN-TOEFL-80.txt')]
    assert len(out) == 80 and all(len(x) == 5 for x in out)
    return out


def battig():
    """Optional Battig category pairs. Some words belong to several classes."""
    rows = csv.DictReader(read('battig.csv'))
    return [(r['word'].lower(), r['category']) for r in rows if r['word']]


if __name__ == '__main__':
    for f in (simlex, categories, tagged, relations, toefl, battig):
        print(f.__name__, len(f()))
