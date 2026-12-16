"""Load the bracket links of a pinned, public Sudocode checkout. No book text is vendored."""
import hashlib, json, re, sys
from pathlib import Path
from collections import defaultdict

FILE=Path(__file__).resolve().parent/'data'/'dict.json'
REF='b4390e3f7cf1fe66ac8d50e6d7708351a16a1977'
HASH='6fe04c62e48373111be91faf4a8679466cf4ce7beb602d1b238e3f78f485bf37'

def cache(root):
    root=Path(root)
    d={p.relative_to(root).as_posix():p.read_text(encoding='utf8')
       for p in (root/'usr/share/dict').rglob('*.md')
       if 'alphabet' not in p.relative_to(root).parts and p.name!='README.md'}
    verify(d)
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')

def verify(d):
    raw=json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    if hashlib.sha256(raw).hexdigest()!=HASH:
        raise ValueError('Please use the-book-of-us/sudocode at '+REF)

def definitions():
    d=json.loads(FILE.read_text(encoding='utf8'))
    verify(d)
    terms=defaultdict(list)
    for k,v in sorted(d.items()):
        for link in re.findall(r'\[\[([^\]]+)\]\]',v):
            # Keep the displayed words, excluding directory paths and section anchors.
            text=link.split('|')[-1].rsplit('/',1)[-1].split('#')[0].lower()
            terms[Path(k).stem.lower()].extend(text.split())
    return {k:v for k,v in terms.items() if v}

if __name__=='__main__':
    if len(sys.argv)>1: cache(sys.argv[1])
    d=definitions()
    print(len(d),'headwords with definitions,',sum(map(len,d.values())),'words')
    for k in ('had','made','king','milk'):
        print(k,'=',*d[k])
