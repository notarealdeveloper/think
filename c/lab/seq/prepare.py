"""Fetch three public English sources and create train-only vocabularies."""
import array, hashlib, json, re, sys
from pathlib import Path
from collections import Counter
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parent/'data'
RAW = 'https://raw.githubusercontent.com/'
SOURCES = {
    'shake': ('karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt','7dcb3a2d4cc3b48b6283dd46870bfeb78f88aac9'),
    'austen': ('GITenberg/Pride-and-Prejudice_1342/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342-0.txt','20c3737a33af2501e4c0597285ad630ef42e8e46'),
    'bible': ('thiagobodruk/bible/4df01c77a3d91e261db756e9230a77ad0f0bb582/json/en_kjv.json','00720bda5a8b79412529b0375764022c5ef8662a'),
}

def source(name):
    url, sha = SOURCES[name]
    path = ROOT/(name+'.txt')
    if not path.exists():
        path.write_bytes(urlopen(RAW+url,timeout=90).read())
    raw = path.read_bytes()
    if hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()!=sha:
        raise ValueError(f'{path} differs from Git blob {sha}')
    return raw.decode('utf-8-sig')

def tokenize(s):
    s=s.lower().translate(str.maketrans({'’':"'",'‘':"'",'“':'"','”':'"','_':''}))
    return re.findall(r"[a-z]+(?:'[a-z]+)*|\d+|[^a-z0-9\s]",s)

def write(name,parts,cap=4096):
    counts = Counter(parts[0])
    vocab = ['<unk>']+[w for w,f in counts.most_common(cap-1) if f>=2]
    ids = dict(zip(vocab,range(len(vocab))))
    d = ROOT/name
    d.mkdir(exist_ok=True)
    (d/'vocab.txt').write_text('\n'.join(vocab)+'\n',encoding='utf-8')
    print(name, 'V',len(vocab))
    for split,words in zip(['train','valid','test'],parts):
        data = array.array('H',(ids.get(w,0) for w in words))
        if sys.byteorder!='little': data.byteswap()
        (d/(split+'.bin')).write_bytes(data.tobytes())
        print(split,len(words),'unknown',data.count(0),hashlib.sha256(data.tobytes()).hexdigest()[:16])

def main():
    ROOT.mkdir(exist_ok=True)
    for name in SOURCES:
        s=source(name)
        if name=='austen':
            s=s[s.index('Chapter 1'):s.index('*** END OF THIS PROJECT')]
        if name=='bible':
            name='torah'
            s=' '.join(v for book in json.loads(s)[:5] for c in book['chapters'] for v in c)
        w=tokenize(s)
        i,j=len(w)*8//10,len(w)*9//10
        write(name,(w[:i],w[i:j],w[j:]))

if __name__=='__main__': main()
