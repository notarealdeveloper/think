"""Webster-derived GCIDE, one token sequence per ASCII alphabetic headword.

Fetch the alphabetical gloss files from a pinned revision. Keep every
source sense in order, including examples, synonym glosses and cross-
references. The source abbreviates some "see ..." entries as ___word.
Tokenization turns these back into links by retaining the word. Synonym
labels, parts of speech and external judgements are never added.

Source and conversion notes:
https://github.com/aviaryan/gcide-dictionary-json/tree/d47f769a805c91090ead554a3048e146306a91fd
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from string import ascii_lowercase
from sys import intern
from urllib.request import urlopen

REV = "d47f769a805c91090ead554a3048e146306a91fd"
ROOT = Path(__file__).resolve().parent / "data" / "webster"
BASE = f"https://raw.githubusercontent.com/aviaryan/gcide-dictionary-json/{REV}/json_files/"
# Git blob IDs from the upstream tree, a through z.
BLOBS = (
    "4db3936853d3981a29742d517aa32be66b41ff1c",
    "e673b06c53295b98d4757919f8061dc4a563b522",
    "9e0809995457eef28ce9a8116f1a5386faa38268",
    "91b75fca77b9b95512d94b989b8b598ca3d6bdb6",
    "84490f1ac3f40e2404783b46b0a2f73b9ab5b9f5",
    "a04a8bd2ec65f2299bc38237e7345b1d6a690613",
    "db044580d67bb5ec43824ae2b96dc0578756d3ff",
    "888dc30b3538a2a1877289a8e146f10b780e84cb",
    "b392e0b882241fd92fd3473c5621e3234325b840",
    "37b8a09a1e2712507e61f1737cf569405e766635",
    "9ccb21189dd489880b0d8fa48e0a49077907d4c9",
    "954d7f5d33d8a34eed8b6f074ba561e6cc511e65",
    "ffad3869d773abc6f5d123a8e0dd6870aa69b0f5",
    "8feb5f824a3b3f21132a3b446bfd16bb9ba7e153",
    "6362d1b59f071e4b54a5de9c6b3cfda63d7a7246",
    "3dbb5bb3426f2ee892ea20fbd9ee96e0be8ac606",
    "5c41325e018051384cf0f4138845e6a20cca943a",
    "d6e73874f429137d594bc3ea8d94d638b00d2ebd",
    "0b7c881efde58b1f002e96e55dc3d8238d0c87e0",
    "810de5828e5241c8aaa44e19b11e33c0f6dcb0fc",
    "8aaf0b72332a715cd7982bb1a42663d437826be5",
    "622e4d99ade076971cc9b9b9f04af5d00eade4ae",
    "dfe794b39662c92d0eb9cbe9ab020eb1a2fb1c08",
    "5cd1db887a678d0c25a41132eddb22556c7ff51d",
    "01eea0b4d5de5c75ca719677435ed3c83a41759e",
    "8d86bf91d928b39e91337ce48925bd81902c8db9",
)
WORD = re.compile(r"[a-z]+")


def entries():
    """Yield source entries in file order, preserving any repeated keys."""
    ROOT.mkdir(parents=True, exist_ok=True)
    for letter, digest in zip(ascii_lowercase, BLOBS, strict=True):
        path = ROOT / f"gcide_{letter}.json"
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(BASE + path.name, timeout=90) as response:
                raw = response.read()
        if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != digest:
            raise ValueError(f"Unexpected dictionary blob {path.name}")
        if not path.exists():
            path.write_bytes(raw)
        yield from json.loads(raw, object_pairs_hook=list)


def definitions(first=False):
    """Map headwords to all definition tokens or only the first nonempty sense."""
    words = defaultdict(list)
    for key, senses in entries():
        name = intern(key.lower())
        if not WORD.fullmatch(name) or (first and name in words):
            continue
        for sense in senses:
            tokens = WORD.findall(sense.lower())
            if tokens:
                words[name].extend(map(intern, tokens))
                if first:
                    break
    return dict(words)


if __name__ == "__main__":
    for first in (False, True):
        d = definitions(first)
        symbols = set(d)
        for row in d.values():
            symbols.update(row)
        print("first" if first else "all", len(d), "headwords,",
              sum(map(len, d.values())), "tokens,", len(symbols), "symbols,",
              max(map(len, d.values())), "longest row")
