"""Build the tables and check replays against two independent logs."""
from pathlib import Path
import csv, statistics, argparse

HERE=Path(__file__).resolve().parent
SEEDS=range(20,25)
BOOKS=['austen','shake','torah']
STEPS=[0,32,128,256,512]
def merge(prefix,file,expected):
    chunks=[]
    for seed in SEEDS:
        lines=(HERE/'raw'/f'{prefix}{seed}.csv').read_text().splitlines()
        assert len(lines)==expected+1 and all(x.split(',')[1]==str(seed) for x in lines[1:])
        if chunks: assert lines[0]==chunks[0]
        chunks.extend(lines[1:] if chunks else lines)
    (HERE/file).write_text('\n'.join(chunks)+'\n')

def load(file):
    with (HERE/file).open() as f:
        return [{k:(v if k in ('mode','book') else float(v)) for k,v in row.items()}
                for row in csv.DictReader(f)]

def matching(rows,**criteria):
    return [r for r in rows if all(r[k]==v for k,v in criteria.items())]

def mean(rows,key):
    return statistics.mean(r[key] for r in rows)

def avg(rows,**kw):
    items=matching(rows,**kw)
    assert len(items)==5 and sorted(r['seed'] for r in items)==list(SEEDS)
    return {k:mean(items,k) for k in items[0] if k not in ('book','mode')}

def summary():
    trial=load('train.csv')
    sep=load('separate.csv')
    absent=load('absent.csv')
    base=load('../words.csv')
    for book in BOOKS:
        for seed in SEEDS:
            for step in STEPS:
                sel=dict(book=book,seed=seed,step=step)
                f,=matching(trial,mode='free',**sel)
                b,=matching(base,mode='both',**sel)
                assert all(abs(f[k]-b[k])<1e-7 for k in ('bits','accuracy','defined_bits'))
            r,=matching(sep,book=book,seed=seed,mode='replay')
            assert all(abs(f[k]-r[k])<1e-7 for k in ('bits','accuracy','defined_bits','pos','auc'))
            ref,=matching(trial,book=book,seed=seed,mode='free',step=0)
            for m in ['sign','fixed']:
                assert all(row['flipped']==0 and row['pos']==ref['pos'] and row['auc']==ref['auc']
                           for row in matching(trial,book=book,seed=seed,mode=m))
            stable,=matching(sep,book=book,seed=seed,mode='stable')
            assert stable['in_flips']==0 and stable['pos']==ref['pos'] and stable['auc']==ref['auc']
    print('Reproduced the earlier combined-code run and independently replayed its final checkpoint.')
    print('The fixed, sign-constrained and separate fixed inputs preserve every initial sign.')
    print('Means over five seeds. Perplexity = 2 ** mean bits. All percentages except AUC and cosine.')
    for book in BOOKS:
        print('\n',book)
        print('mode step ppl covered_ppl top1 pos auc float_pos float_auc flipped cosine rare% frequent%')
        for m in ('free','sign','fixed','joint'):
            for step in STEPS:
                r=avg(trial,book=book,step=step,mode=m)
                print('%5s %3d %6.2f %6.2f %5.2f %5.2f %.4f %5.2f %.4f %5.2f %.4f %5.2f %5.2f'%(
                       m,step,2**r['bits'],2**r['defined_bits'],100*r['accuracy'],100*r['pos'],r['auc'],
                       100*r['float_pos'],r['float_auc'],100*r['flipped'],r['cosine'],
                       100*r['rare_flips'],100*r['frequent_flips']))
        print('mode ppl covered_ppl after_ppl pos auc output_pos output_auc input_flips output_flips ridge_pos ridge_auc')
        for m in ('replay','twins','stable'):
            r=avg(sep,book=book,mode=m)
            print('%6s %6.2f %6.2f %6.2f %5.2f %.4f %5.2f %.4f %5.2f %5.2f %5.2f %.4f'%(
                  m,2**r['bits'],2**r['defined_bits'],2**r['after_bits'],100*r['pos'],r['auc'],
                  100*r['out_pos'],r['out_auc'],100*r['in_flips'],100*r['out_flips'],
                  100*r['ridge_pos'],r['ridge_auc']))
        print('masked-coffee absent step coffee_flips_of_64 cosine absent_flips% pos auc')
        for step in STEPS:
            r=avg(absent,book=book,step=step)
            print('%3d %3d %3d %4.1f % .4f %5.2f %5.2f %.4f'%(
                  r['masked_coffee'],r['absent'],step,r['coffee_flips'],r['coffee_cosine'],
                  r['flipped']*100,100*r['pos'],r['auc']))
    print('\nEqual weight to each seed and corpus. Macro averages, no pooling of perplexity.')
    for m in ('free','sign','fixed','joint'):
        for i in STEPS:
            rows=matching(trial,mode=m,step=i)
            print('%5s %3d '%(m,i),*(f'{k} {100*mean(rows,k):.2f}%' for k in ('pos','auc','float_pos','float_auc','flipped')))
    for mode in ('replay','twins','stable'):
        rows=matching(sep,mode=mode)
        print(mode,*(f'{k} {100*mean(rows,k):.2f}%' for k in ('pos','auc','ridge_pos','ridge_auc','in_flips','out_flips')))
    for i in (0,512):
        rows=matching(absent,step=i)
        print('absent',i,'coffee',round(mean(rows,'coffee_flips'),2),'of 64',
              *(f'{k} {100*mean(rows,k):.2f}%' for k in ('pos','auc','flipped')))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merge',action='store_true')
    a=parser.parse_args()
    if a.merge:
        merge('','train.csv',60)
        merge('sep','separate.csv',9)
        merge('abs','absent.csv',15)
    summary()
