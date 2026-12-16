"""Independent mean transparency judgments in LADEC v1 (Gagné et al., 2019).

https://pmc.ncbi.nlm.nih.gov/articles/PMC6797637/
The pinned public CSV stays under the ignored data directory.
"""
from collections import Counter
import csv
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen

FILE = 'LADECv1-2019.csv'
URL = ('https://raw.githubusercontent.com/PranavAga/compounds-analysis/'
       '9e1d19ffdb2263567596ba675fa72a8ff1af6c7d/data/' + FILE)
HASH = '20f12e41cbe069505f8fae28029bdf1109aa673b'
PATH = Path(__file__).resolve().parents[1]/'data'/'morph'/FILE


def ladec(unique=True):
    """Return (compound, left, right, ratingcmp, ratingC1, ratingC2) rows.

    Higher scores indicate greater whole-word transparency and retention
    of the first and second constituents' meanings, respectively. Exclude
    compounds with multiple accepted parses by default.
    """
    if PATH.exists():
        raw = PATH.read_bytes()
    else:
        with urlopen(URL, timeout=90) as f:
            raw = f.read()
    if sha1(b'blob %d\0' % len(raw) + raw).hexdigest() != HASH:
        raise ValueError('Unexpected Git blob for ' + FILE)
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True, parents=True)
        PATH.write_bytes(raw)
    items = []
    for row in csv.DictReader(raw.decode('utf-8').splitlines()):
        w, a, b = row['stim'], row['c1'], row['c2']
        if row['correctParse'] != 'yes' or a + b != w:
            continue
        if not (w.isascii() and w.isalpha() and w.islower() and a and b):
            continue
        ratings = [row[k] for k in ('ratingcmp', 'ratingC1', 'ratingC2')]
        if all(ratings):
            items.append((w, a, b, *map(float, ratings)))
    if unique:
        counts = Counter(row[0] for row in items)
        items = [row for row in items if counts[row[0]] == 1]
    return items


if __name__ == '__main__':
    records = ladec()
    assert len(ladec(False)) == 8115
    assert len(records) == len({row[0] for row in records}) == 8109
    assert all(0 <= x <= 100 for row in records for x in row[3:])
    print(len(records), 'compounds with a unique accepted split and complete ratings')
