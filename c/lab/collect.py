"""Rebuild both public filesystem fixtures. No filenames or bytes get saved."""
from pathlib import Path
import random
import os
import stat

here = Path(__file__).resolve().parent
def structure(root):
    # Stable preorder. Each line names a node's parent, with node 0 its own parent.
    parents = [0]
    def visit(path, index):
        for entry in sorted(os.scandir(path), key=lambda e:e.name):
            if entry.is_symlink():
                continue
            parents.append(index)
            if entry.is_dir(follow_symlinks=False):
                visit(entry.path, len(parents)-1)
    visit(root,0)
    return parents

def metadata(root,n=2048,exclude=()):
    records = set()
    for f in Path(root).rglob('*'):
        info = f.lstat()
        if stat.S_ISREG(info.st_mode):
            pair = info.st_size, info.st_mtime_ns // 10**9
            if min(pair)>=0 and max(pair)<2**32:
                records.add(pair)
    return random.Random(42).sample(sorted(records.difference(exclude)),n)

if __name__ == '__main__':
    icons = structure('/usr/share/icons')
    locale = metadata('/usr/share/locale')
    docs = metadata('/usr/share/doc',512,locale)
    docs += metadata('/usr/include',512,locale+docs)
    calibration = metadata('/usr/share/doc',256,locale+docs)
    calibration += metadata('/usr/include',256,locale+docs+calibration)
    (here/'init'/'calibration.tsv').write_text(''.join(f'{s}\t{t}\n' for s,t in calibration))
    (here/'init'/'docs.tsv').write_text(''.join(f'{s}\t{t}\n' for s,t in docs))
    print(len(icons),'paths and',len(locale),'distinct (size, mtime) pairs')
    (here/'route'/'icons.txt').write_text(''.join(f'{p}\n' for p in icons))
    (here/'init'/'files.tsv').write_text(''.join(f'{s}\t{t}\n' for s,t in locale))
