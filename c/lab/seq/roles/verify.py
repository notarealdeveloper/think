"""Check two-head native exports. Uses only NumPy and Python standard library."""
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
for name in ('austen','shake','torah'):
    d=HERE.parent/'data'/name
    v=len((d/'vocab.txt').read_text().splitlines())
    for split in ('valid','test'):
        y=np.fromfile(d/(split+'.bin'),dtype='<u2')[1:]
        p=np.memmap(d/('native_'+split+'.bin'),mode='r',dtype='<u4').reshape(-1,v)
        assert len(y)==len(p) and p.min()>0
        mass=p.sum(1,dtype=np.int64)
        error=np.max(np.abs(mass-(1<<28)))
        assert error<=v*4+192
        b=-np.log2(p[np.arange(len(y)),y]/mass)
        print(name,split,len(y),'ppl %.4f hit %.4f%% max_mass_error %.3g' %
              (2**b.mean(),100*np.mean(p.argmax(1)==y),error/(1<<28)))
