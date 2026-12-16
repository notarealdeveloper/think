"""Fetch and audit the quarter-note JSB benchmark. No pickle or dependencies.

Source and original split documentation
https://github.com/czhuang/JSB-Chorales-dataset/tree/9a7f733ddb4ed91f48da64ac7f0f621c34aadd4d

N. Boulanger-Lewandowski, P. Vincent and Y. Bengio (2012), Modeling Temporal
Dependencies in High-Dimensional Sequences, ICML. The JSON release provides
simultaneously sounding MIDI pitches at each grid point. It does not specify
voicing, articulation, or whether an identical pitch is held or struck again.
"""
import hashlib
import itertools
import json
from pathlib import Path
import urllib.request

COMMIT = '9a7f733ddb4ed91f48da64ac7f0f621c34aadd4d'
BLOB = 'ff93746647d1f5af2f719d235329c294267f3088'
URL = ('https://raw.githubusercontent.com/czhuang/JSB-Chorales-dataset/'
       + COMMIT + '/jsb-chorales-quarter.json')
FILE = Path(__file__).resolve().parent / 'data' / 'music.json'


def fetch():
    if FILE.exists():
        raw = FILE.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest() != BLOB:
        raise ValueError('unexpected Git hash for ' + str(FILE))
    songs = json.loads(raw)
    if not FILE.exists():
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_bytes(raw)
    return songs


def signature(song):
    # Even a transposition or a changed number of repeats should match.
    low = min(pitch for frame in song for pitch in frame)
    return tuple(tuple(pitch - low for pitch in frame)
                 for frame, _ in itertools.groupby(song))


def windows(pieces, n):
    for piece in pieces:
        frames = list(map(tuple, piece))
        for i in range(len(frames) - n + 1):
            yield tuple(frames[i:i+n])


def audit(songs):
    seen = {tuple(frame) for song in songs['train'] for frame in song}
    all_songs = set()
    all_chords = set()
    for split in ('train', 'valid', 'test'):
        frames = [tuple(f) for song in songs[split] for f in song]
        for song in songs[split]:
            s = signature(song)
            if s in all_songs:
                raise ValueError('duplicate piece after collapsing repeats and transposing')
            all_songs.add(s)
        if any(len(f) > 4 or tuple(sorted(set(f))) != f or
               any(not 43 <= pitch <= 96 for pitch in f) for f in frames):
            raise ValueError('unexpected chord')
        all_chords.update(frames)
        print(split, 'songs', len(songs[split]), 'frames', len(frames),
              'types', len(set(frames)), 'rests', frames.count(()),
              'frames absent from train', sum(f not in seen for f in frames))
    print(len(all_chords), 'distinct chords across', len(all_songs), 'distinct pieces')
    # Distinct pieces can still share passages. Keep the published split intact.
    train = set(windows(songs['train'], 8))
    for split in ('valid', 'test'):
        other = list(windows(songs[split], 8))
        print(split, 'eight-frame windows seen in train',
              sum(x in train for x in other), 'of', len(other))
        for i, piece in enumerate(songs[split]):
            if tuple(map(tuple, piece)) in set(windows(songs['train'], len(piece))):
                print(split, 'piece', i, 'contained in a longer training piece')


if __name__ == '__main__':
    audit(fetch())
