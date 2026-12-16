"""Export a self-contained, offline demo. The browser scores the real bits."""
import base64
from pathlib import Path
from measure import *

def demo(target):
    t=Tests(HERE/'data/webster-19-scrub')
    choices={'fruit','vegetable','bird','ground_mammal','musical_instrument','furniture',
             'tree','clothing','appliance','insect','container','water_animal','amphibian_reptile','building'}
    sel=[i for i,w in enumerate(t.cats) if t.cats[w] in choices]
    labels=[list(t.cats)[i] for i in sel]
    bits=[]
    for x in [np.load(t.folder/'center4.npy')[t.bx],
              np.load(t.folder/'slice4.npy')[t.bx],
              np.load(t.folder/'center1.npy')[t.bx],
              np.load(HERE/'data/webster-19/position.npy',mmap_mode='r')[t.sel[t.bx]]]:
        bits.append(base64.b64encode(x[sel].astype('<u8').tobytes()).decode())
    info={'words':labels,'categories':[t.cats[w].replace('_',' ') for w in labels],
          'far':t.hard[np.ix_(sel,sel)].astype(int).tolist(),'bits':bits}
    for name in ('center','depths'):
        z=np.loadtxt(HERE/(name+'.txt'),skiprows=1)
        with open(HERE/'results.csv') as f:
            initial=list(csv.DictReader(f))
        def value(j):
            if name=='depths' and j<3:
                return np.mean([float(row['far_nearest']) for row in initial
                               if row['scrub']=='1' and row['model']=='hop'+str(j)])
            return z[z[:,1]==j,12].mean()
        info[name]=[round(100*float(value(j)),2) for j in range(1,9)]
        assert all(0<=x<=50 for x in info[name])
    template=(HERE/'demo.html.in').read_text()
    Path(target).write_text(template.replace('@@DATA@@',json.dumps(info,separators=(',',':'))),encoding='utf-8')
if __name__=='__main__':
    import sys
    demo(sys.argv[1])
