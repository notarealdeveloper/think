"""Emit catalog and one compressed ID sequence per piece, as unsigned integers."""
import itertools
import json
from pathlib import Path

def main():
    music = json.loads(Path('../data/music.json').read_text())
    all_rows = {tuple(x) for songs in music.values() for song in songs for x in song}
    train = {tuple(x) for song in music['train'] for x in song}
    assert len(train)==2420
    rows = sorted(train) + sorted(all_rows - train)
    ids = {x:i for i,x in enumerate(rows)}
    assert len(rows)==3141
    print(len(rows))
    for x in rows:
        print(*(x + (0,)*(4-len(x))))
    for split in ('train','test'):
        print(len(music[split]))
        for song in music[split]:
            items = [ids[tuple(frame)] for frame,_ in itertools.groupby(song)]
            print(len(items), *items)

if __name__ == '__main__':
    main()
