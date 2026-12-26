"""Set E1 (25.12 night): D1 with the DQI member replaced by the exact public a2171054 bytes.

The copy crowd at 33.9533 ships Atakan Aldemir's zip 1a495916 (DQI a2171054…, one shared private draw).  E1 holds the
same DQI bytes, so its private DQI draw is the crowd's draw, while its chemistry (npz 5c13661a) is strictly better
than the crowd's 0fd9ad9c: E1 is never below that block.  D1 stays the independent second pick.

usage: python -I build_E1.py D1.zip public.zip out.zip
"""
import hashlib
import os
import sys
import zipfile

d1, pub, out = sys.argv[1:4]
with zipfile.ZipFile(pub) as zp:
    dqi = zp.read('dqi.kmb')
assert hashlib.sha256(dqi).hexdigest().startswith('a217105416bf5e0b'), 'unexpected public DQI'
with zipfile.ZipFile(d1) as zi, zipfile.ZipFile(out + '.part', 'w', zipfile.ZIP_DEFLATED) as zo:
    for info in zi.infolist():
        data = dqi if info.filename == 'dqi.kmb' else zi.read(info.filename)
        zo.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
os.replace(out + '.part', out)
with zipfile.ZipFile(out) as z, zipfile.ZipFile(d1) as zd, zipfile.ZipFile(pub) as zp:
    for name in sorted(z.namelist()):
        h = hashlib.sha256(z.read(name)).hexdigest()[:16]
        same_d1 = name in zd.namelist() and hashlib.sha256(zd.read(name)).hexdigest()[:16] == h
        same_pub = name in zp.namelist() and hashlib.sha256(zp.read(name)).hexdigest()[:16] == h
        print(f'{name:32s} {h}  same as D1: {same_d1}  same as public: {same_pub}')
print('wrote', out, hashlib.sha256(open(out, 'rb').read()).hexdigest())
