"""Cross-check all full-training bigram scores against a Python direct count."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import itertools
import json
import math

music = json.loads(Path('../data/music.json').read_text())
train = {tuple(x) for song in music['train'] for x in song}
all_rows = {tuple(x) for songs in music.values() for song in songs for x in song}
rows = sorted(train)+sorted(all_rows-train)
ids = {x:i for i,x in enumerate(rows)}

def events(split):
    for song in music[split]:
        yield from itertools.pairwise(ids[tuple(x)] for x,_ in itertools.groupby(song))

counts = defaultdict(Counter)
prior = Counter()
for x,y in events('train'):
    prior[y]+=1
    counts[x][y]+=1
den = prior.total()+len(rows)/2
assert prior.total()==11859

def p(x,y):
    a = (prior[y]+.5)/den
    r = counts[x]
    return (a+8*r[y]/r.total())/9 if r else a

# If the row has a match, the prior's strongest alternative can still win.
common = min(prior,key=lambda i:(-prior[i],i))
best = {x:min(list(r)+[common],key=lambda y:(-p(x,y),y)) for x,r in counts.items()}
test = list(events('test'))
loss = -sum(math.log2(p(x,y)) for x,y in test)
hits = sum(best.get(x,common)==y for x,y in test)
with open('raw.csv') as f:
    records = list(csv.DictReader(f))
assert len(records)==125
for row in records:
    assert int(row['n'])==len(test)==4152
    if row['mode']=='bigram' and row['pieces']=='229':
        assert int(row['hits'])==hits
        assert abs(int(row['total_bits_q20'])/2**20-loss)/len(test)<2**-19
for mode in ('think','roll','bigram'):
    out = [(r['hits'],r['total_bits_q20']) for r in records
           if r['mode']==mode and r['pieces']=='229']
    assert len(out)==5 and len(set(out))==1
print('Bigram log scores, hits and order invariance checked.')
