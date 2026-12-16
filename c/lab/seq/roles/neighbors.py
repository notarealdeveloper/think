"""Inspect the ten categorical attributes learned for each training word."""
import numpy as np
from roles import read,cluster,SIZES

for name,queries in (('austen','she elizabeth darcy charlotte wickham mr her your believe letters very house more much said would be dear'),
                     ('torah','his thou aaron moses thy egypt abraham israel man woman seven twelve silver bread oil goats lamb altar water son hand lord eat'),
                     ('shake','king richard lord henry anne york his shall thou lady good my mine hath heavens love eyes like know')):
    vocab,tr,_=read(name)
    rows=np.column_stack([cluster(tr,len(vocab),k,k+3) for k in SIZES]).astype('u1')
    print(name,rows.shape,rows.nbytes,'bytes')
    for w in queries.split():
        if w not in vocab:continue
        i=vocab.index(w)
        match=(rows==rows[i]).sum(1)
        rank=np.argsort(-match,kind='stable')
        print(w,*[f'{vocab[j]}({match[j]})' for j in rank if j!=i and match[j]][:6])
