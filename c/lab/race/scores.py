"""All timing and loss summaries are derived from the paired logs."""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SEEDS=range(20,25)
def paths(tag):
    return [ROOT/'raw'/tag/f'{s}.csv' for s in SEEDS]

def merge(tag,output):
    files=paths(tag)
    with (ROOT/output).open('w') as out:
        for i,p in enumerate(files):
            rows=p.read_text().splitlines()
            if i==0: header=rows[0]
            assert rows[0]==header
            out.write('\n'.join(rows[(1 if i else 0):])+'\n')

def load(file,split='test',book=None):
    group=defaultdict(lambda:defaultdict(list))
    with (ROOT/file).open() as f:
        for row in csv.DictReader(f):
            if row.get('split','test')!=split or book!=row.get('book'): continue
            m=row.pop('mode')
            row.pop('split',None)
            row.pop('book',None)
            r={k:float(v) for k,v in row.items()}
            r['s']=r['wall_ns']/1e9
            group[m][int(r['seed'])].append(r)
    assert group
    for m,curves in group.items():
        assert sorted(curves)==list(SEEDS)
        for s,line in curves.items():
            assert [r['step'] for r in line]==[r['step'] for r in group['random'][20]]
            assert [r['observations'] for r in line]==[r['observations'] for r in group['random'][s]]
            assert all(a['s']<b['s'] for a,b in zip(line,line[1:]))
    return group

def avg(recs):
    return {k:st.mean(r[k] for r in recs) for k in recs[0]}

def by_step(curves):
    return [avg(list(xs)) for xs in zip(*curves.values())]

def at(curves,t):
    # Only observed checkpoints. Never use a model from the future.
    return [max((r for r in line if r['s']<=t),key=lambda r:r['step']) for line in curves.values()]

def describe_chords(file):
    dev=load(file,'valid')
    te=load(file)
    print(file,'validation selects one checkpoint per condition by mean loss')
    for m,curves in te.items():
        best=min(by_step(dev[m]),key=lambda r:r['bits'])
        line=by_step(curves)
        r=next(r for r in line if r['step']==best['step'])
        print('%10s embed_ms %.3f setup_ms %.3f step %3d sec %.3f bits %.4f ppl %.2f top1 %.3f%% top5 %.3f%% seen %.4f novel %.4f'%(
            m,r['embed_ns']/1e6,r['setup_ns']/1e6,r['step'],r['s'],r['bits'],2**r['bits'],r['accuracy']*100,r['top5']*100,r['seen_bits'],r['new_bits']))
    print('seconds | last observed checkpoint per seed | random / think PPL | top-1 % | paired bits wins')
    for t in [.01,.05,.1,.2,.25,.5,1,1.5,2,2.5,3,4,5,8,12,16]:
        if t>min(l[-1]['s'] for m in ['random','think'] for l in te[m].values()): continue
        rng,think=[at(te[m],t) for m in ['random','think']]
        a,b=avg(rng),avg(think)
        print('%5.2f %4.1f %4.1f %7.2f %7.2f %5.2f %5.2f %d'%(
            t,a['step'],b['step'],2**a['bits'],2**b['bits'],a['accuracy']*100,b['accuracy']*100,
            sum(y['bits']<x['bits'] for x,y in zip(rng,think))))
    for m in ['random','think']:
        for target in [9,8]:
            costs=[next((r['s'] for r in line if r['bits']<=target),None) for line in te[m].values()]
            print(m,'first observation <=',target,'bits',*[round(t,3) if t else '-' for t in costs])

def describe_words():
    for name in ('austen','torah','shake'):
        d=load('words.csv',book=name)
        first=d['random'][20][0]
        print(name,'%d/%d vocabulary, %d/%d test targets'%(first['matched'],first['vocab'],first['defined_n'],first['n']))
        print('mode, mean embedding ms, then for each step mean wall seconds, ppl, defined target bits and immediately following bits')
        for m,lines in d.items():
            print(m, '%.3f'%(by_step(lines)[0]['embed_ns']/1e6))
            for r in by_step(lines):
                print(' %3d %.4f %.2f %.5f %.5f'%(r['step'],r['s'],2**r['bits'],r['defined_bits'],r['after_bits']))

if __name__=='__main__':
    import sys
    for tag,file in [('','chords.csv'),('input','input.csv'),('long','frozen.csv'),('words','words.csv')]:
        if '--merge' in sys.argv: merge(tag,file)
        if tag=='words': describe_words()
        else: describe_chords(file)
