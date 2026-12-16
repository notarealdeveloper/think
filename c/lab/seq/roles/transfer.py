"""Filter test questions to three alphabetic words including a new prefix."""
from roles import HERE,read,new_pairs
import numpy as np

# Illustrations chosen after inspecting improvements on the test set.
for name,example in (('austen',2446),('shake',1132),('torah',1337)):
    d=HERE.parent/'data'/name
    vocab,tr,y=read(name,'test')
    lexical=np.array([w.isascii() and w.isalpha() for w in vocab])[y]
    mask=new_pairs(tr,y)
    mask[1:] &= lexical[:-2] & lexical[1:-1] & lexical[2:]
    print(name,int(mask.sum()))
    assert mask[example]
    print(' '.join(vocab[w] for w in y[example-3:example+1]),'->',vocab[y[example+1]])
    for key in ('kn','roles'):
        a=np.load(d/(key+'.npz'))
        print(key, 'ppl %.4f hit %.4f%%'%(2**a['bits'][mask].mean(),100*a['hit'][mask].mean()),
              'example p %.6f'%(2**(-a['bits'][example])), 'top',vocab[a['guess'][example]])
