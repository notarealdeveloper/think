"""Aggregate integer statistics after the timed runs."""
import csv, statistics
from collections import defaultdict

groups = defaultdict(list)
with open("raw.csv") as f:
    for r in csv.DictReader(f):
        groups[r.pop("mode"),int(r["pieces"])].append({k:int(v) for k,v in r.items()})
print("mode      pieces   init us   fit us  test ms   bits    ppl   hit %")
for (name,pieces),g in groups.items():
    assert len(g)==5
    def med(key):
        return statistics.median(r[key] for r in g)
    bits = statistics.mean(r['total_bits_q20'] / (2**20 * r['n']) for r in g)
    hit = statistics.mean(r['hits']/r['n'] for r in g)
    print(f"{name:9} {pieces:6} {med('init_ns')/1e3:9.1f} {med('fit_ns')/1e3:8.1f}"
          f" {med('test_ns')/1e6:8.2f} {bits:6.3f} {2**bits:6.1f} {100*hit:7.3f}")
