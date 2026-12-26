"""Set X2b (26.12): X2 with the chemistry npz replaced by the public ac97465f (Kaliden Aiarys v18, also shipped by
alex chilton and manwithacat).  Inside the 33.95316 block the private order is chemistry cost, then submission time;
ac97465f is 2.3e-11 cheaper than our 5c13661a and Kaggle-validated (teams at 33.95316 ship it), so an early X2b ranks
above every later ac97465f copy, while X2 (5c13661a) ranks below all of them.

usage: python -I build_X2b.py X2.zip ac97465f.npz out.zip
"""
import hashlib
import os
import sys
import zipfile

x2, npz_path, out = sys.argv[1:4]
npz = open(npz_path, 'rb').read()
assert hashlib.sha256(npz).hexdigest().startswith('ac97465f1d42'), 'unexpected npz'
with zipfile.ZipFile(x2) as zi, zipfile.ZipFile(out + '.part', 'w', zipfile.ZIP_DEFLATED) as zo:
    for info in zi.infolist():
        data = npz if info.filename == 'dfthcsos/submission.npz' else zi.read(info.filename)
        zo.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
os.replace(out + '.part', out)
with zipfile.ZipFile(out) as z, zipfile.ZipFile(x2) as zx:
    for name in sorted(z.namelist()):
        h = hashlib.sha256(z.read(name)).hexdigest()[:16]
        same = hashlib.sha256(zx.read(name)).hexdigest()[:16] == h
        print(f'{name:32s} {h}  same as X2: {same}')
print('wrote', out, hashlib.sha256(open(out, 'rb').read()).hexdigest())
