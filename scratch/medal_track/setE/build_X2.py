"""Set X2 (26.12): D1 with the DQI member replaced by the exact public d2f29d7d bytes (OpenSalt VQCC V11).

The 64-team block at 33.95316 on the public board (snapshot 25.12 19:19 UTC) ships Svanik Kolli's OpenSalt V11 zip
(625fcbfc) byte for byte, so it shares one private draw of DQI d2f29d7d.  d2f29d7d is e00da566 plus one X pair: the
op streams without X ops are identical (noX sha 67d623f68c6c7187), so it fails on the same inputs as e00da566 and
a2171054.  X2 holds the same DQI bytes and our chemistry, so it sits just above that block whenever its draw is clean;
the block sits right at the silver line.

usage: python -I build_X2.py D1.zip d2f29d7d_dqi.kmb out.zip
"""
import hashlib
import os
import sys
import zipfile

d1, dqi_path, out = sys.argv[1:4]
dqi = open(dqi_path, 'rb').read()
assert hashlib.sha256(dqi).hexdigest().startswith('d2f29d7d6634'), 'unexpected DQI'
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
