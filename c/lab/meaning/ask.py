"""Offline inspection after dual.py. No definitions or graph needed to read."""
from build import *

def query(source,word,n=8,positions=12):
    root=HERE/'data'/(source+'-19')
    nd,names=json.loads((root/'names.json').read_text())
    row=names.index(word)
    count=int(np.load(root/'lengths.npy')[row])
    packed=np.load(root/'object.npy',mmap_mode='r')
    code=packed[row]
    if count and positions:
        # Reconstruct symbol and role keys from their fixed seeds.
        symbols=random(len(names),128,19)
        roles=random(min(count,positions),128,19^0x624bcfe)
        recovered=[]
        for role in roles:
            q=code[:128]^role
            d=np.bitwise_count(symbols^q).sum(axis=1)
            tied=np.flatnonzero(d==d.min())
            recovered.append('|'.join(names[k] for k in tied))
        print('Word[j] (approximate)',*recovered,'…' if count>positions else '')
    out=[]
    for start in range(0,nd,2048):
        batch=packed[start:min(nd,start+2048),128:]
        out.extend(np.bitwise_count(batch^code[128:]).sum(axis=1).tolist())
    for k in sorted(range(nd),key=lambda i:out[i])[:n+1]:
        if k!=row: print(names[k],out[k],sep='\t')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',choices=('sudo','webster'))
    p.add_argument('word')
    p.add_argument('--positions',type=int,default=12)
    args=p.parse_args()
    query(**vars(args))
