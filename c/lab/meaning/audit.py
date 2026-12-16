"""Identities used only to remove shortcuts from the second, stricter build."""
from pathlib import Path
import hashlib
from urllib.request import urlopen
import numpy as np
from evaldata.source import categories,simlex,toefl,tagged

BASE='https://raw.githubusercontent.com/samorr/Animals-with-Attributes/479279506002166297babca945cc90de4f2a4360/'
BLOBS={
    "classes.txt": "bb16c79eb64a381d68a5e7a48b31d84feebdedc2",
    "predicate-matrix-binary.txt": "4e974ad2249a17aa486ce48da51be7a0652d5cef",
    "predicates.txt": "cb5b2fed8cf2ffb3663eff2137194fc8b74d8ee4"
}

def animals():
    root=Path(__file__).resolve().parent/'data'/'awa'
    root.mkdir(exist_ok=True,parents=True)
    def load(name):
        p=root/name
        if not p.exists(): p.write_bytes(urlopen(BASE+name,timeout=60).read())
        raw=p.read_bytes()
        assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==BLOBS[name]
        return raw.decode().splitlines()
    x,y=([v.split()[1] for v in load(p)] for p in ('classes.txt','predicates.txt'))
    rows=np.array([list(map(int,t.split())) for t in load('predicate-matrix-binary.txt')])
    assert rows.shape==(50,85)
    return x,y,rows

def erase(a,names):
    # No answer labels are consulted. Treat every option in the same way.
    # Delete any evaluation-to-evaluation edge for the target inventories,
    # and all incoming references to the names of class and animal attributes.
    words=set(categories())
    for q in toefl(): words.update(q)
    for x,y,_,_ in simlex(): words.update((x,y))
    animals_,attrs,_=animals()
    words.update(animals_)
    labels=set(attrs)
    for c in categories().values(): labels.update(c.split('_'))
    membership=np.array([x in words for x in names])
    removed=np.array([x in labels for x in names])
    coo=a.tocoo()
    coo.data[removed[coo.col] | (membership[coo.row]&membership[coo.col])]=0
    coo.eliminate_zeros()
    print('scrub removes',a.nnz-coo.nnz,'of',a.nnz,flush=True)
    return coo.tocsr()
