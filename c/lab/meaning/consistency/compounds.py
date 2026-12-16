"""Does distance from the composed vector track perceived non-compositionality?"""
from encode import DATA, ROOT, json, np, ids, webster
from build import similarity
from transparency import ladec,PATH
from scipy.stats import spearmanr,rankdata
import csv

def add(left,right,between):
    return (left+right)/np.sqrt(2+2*between)

def rho(x,y): return spearmanr(x,y).statistic

def load():
    nd,names=json.loads((ROOT/'names.json').read_text())
    index={w:i for i,w in enumerate(names[:nd])}
    rows=[r for r in ladec() if all(t in index for t in r[:3])]
    with PATH.open(encoding='utf8') as f:
        extra={(r['stim'],r['c1'],r['c2']):r for r in csv.DictReader(f) if r['correctParse']=='yes'}
    def sn(r,col):
        v=extra[r[:3]][col+'_snautCos']
        return 1-float(v) if v else np.nan
    reference=np.array([[sn(r,x) for x in ['c1stim','c2stim','c1c2']] for r in rows]).T
    a,b,c=reference
    return rows, index, add(a,b,c)

def analyze():
    rows,ix,ref=load()
    w,x,y=[ids([ix[r[k]] for r in rows]) for k in range(3)]
    full,left,right=np.array([r[3:] for r in rows]).T
    print('Covered',len(rows),'out of',len(ladec()))
    rv=np.isfinite(ref)
    print('SNAUT cosine sum vs human score',rv.sum(),round(rho(ref[rv],full[rv]),5))
    print('view: whole cosine, negative squared residual, first retention, second retention')
    for label,path in [('identity',ROOT/'id.npy'),('position',ROOT/'position.npy'),
                       ('complete',DATA/'complete.npy'),('redacted',DATA/'codes.npy')]:
        z=np.load(path,mmap_mode='r')
        def cos(i,j):return similarity(z,i,j)/32768.
        a,b,c=cos(w,x),cos(w,y),cos(x,y)
        score=add(a,b,c)
        residual=3-2*(a+b-c)
        if label=='complete': print('complete on SNAUT subset',round(rho(score[rv],full[rv]),5))
        print(label,*[round(r,5) for r in (rho(score,full),rho(-residual,full),
                       rho(a,left),rho(b,right))])
    print('redacted on SNAUT subset',round(rho(score[rv],full[rv]),5))
    print('average both ranks',round(rho(rankdata(ref[rv])+rankdata(score[rv]),full[rv]),5))
    # Keep every compound in the test even if its redacted entry is isolated.
    deg=np.load(DATA/'degree.npy')
    ok=(deg[w]>0)&(deg[x]>0)&(deg[y]>0)
    print('nonisolated',ok.sum(),round(rho(score[ok],full[ok]),5))
    # Resample connected families by the second constituent (shared head).
    rng=np.random.default_rng(187)
    fam=[np.where(y==j)[0] for j in np.unique(y)]
    estimates=[]
    for _ in range(1000):
        links=np.concatenate([fam[k] for k in rng.integers(0,len(fam),len(fam))])
        estimates.append(rho(score[links],full[links]))
    print('head family bootstrap 2.5 and 97.5 percentiles',*np.round(np.percentile(estimates,[2.5,97.5]),5))
    print('rating means by fifth from low agreement to high',
          *[round(full[block].mean(),2) for block in np.array_split(np.argsort(score),5)])
    # At a fixed private-memory budget, does selecting the largest
    # disagreement enrich for human-opaque compounds? Metric was added
    # after looking at the association results, and uses no fitted cutoff.
    quota=len(rows)//10
    opaque=np.argsort(full,kind='stable')[:quota]
    for key,order in [('large angular gap',score),('large SSE',-residual),('small angular gap',-score)]:
        picked=np.argsort(order,kind='stable')[:quota]
        print('slots',quota,key,'bottom-decile overlap',len(set(picked)&set(opaque)),
              'mean human transparency',round(full[picked].mean(),3))
    print('random expected overlap',round(quota**2/len(rows),2))
    # Relative constituent evidence. Does the closer constituent also receive
    # the higher independent human retention rating within this very word?
    delta=(a-b)*(left-right)
    print('within-word constituent order',round(np.mean((delta>0)+.5*(delta==0)),5),
          'always right',round(np.mean((right>left)+.5*(left==right)),5))
    print('illustrations: word, sum cosine, rank percentile, perceived transparency')
    for i,r in enumerate(rows):
        if r[0] in ('butterfly','blackbird','blackboard','snowball','goldfish','pineapple',
               'carpet','firefly','honeymoon','horseshoe','rainbow','sunflower','breakfast',
               'sunrise','teaspoon','greenhouse','hotdog','cupboard','seahorse'):
            print(r[0],round(score[i],5),round(100*rankdata(score)[i]/len(score),2),round(full[i],1))

if __name__=='__main__': analyze()
