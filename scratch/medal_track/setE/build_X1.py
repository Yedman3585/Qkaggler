"""Set X1 (25.12 night): D1 with the DQI member replaced by the exact public f49a1192 bytes.

The 443-team block at 33.94667 on the public board ships the f49a1192 composition byte for byte (one shared private
draw).  X1 holds the same DQI bytes and a chemistry at least as good, so it is never below that block.  Paired with
D1 (independent a2171054 re-hash) it removes the case "block clean, our picks fail".

usage: python -I build_X1.py D1.zip f49a1192_dqi.kmb out.zip
"""
import hashlib
import os
import sys
import zipfile

d1, dqi_path, out = sys.argv[1:4]
dqi = open(dqi_path, 'rb').read()
assert hashlib.sha256(dqi).hexdigest().startswith('f49a11922191ac96'), 'unexpected DQI'
with zipfile.ZipFile(d1) as zi, zipfile.ZipFile(out + '.part', 'w', zipfile.ZIP_DEFLATED) as zo:
    for info in zi.infolist():
        data = dqi if info.filename == 'dqi.kmb' else zi.read(info.filename)
        zo.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
os.replace(out + '.part', out)
with zipfile.ZipFile(out) as z, zipfile.ZipFile(d1) as zd:
    for name in sorted(z.namelist()):
        h = hashlib.sha256(z.read(name)).hexdigest()[:16]
        same = hashlib.sha256(zd.read(name)).hexdigest()[:16] == h
        print(f'{name:32s} {h}  same as D1: {same}')
print('wrote', out, hashlib.sha256(open(out, 'rb').read()).hexdigest())
