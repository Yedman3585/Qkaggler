"""Set X3 (26.12): X2b with dqi.kmb replaced by the exact public bytes of f05f4d57 (Atakan Aldemir's V14 = DQI
a2171054 conjugated by a coordinate map, 0 Toffoli change), the DQI of the new 33.95328 block.  The block ships the
chemistry npz 0fd9ad9c (official 243,995,920.29603); X3 keeps ac97465f (243,995,920.04753) on the same loaders, so it
ranks above every member of that block that ships 0fd9ad9c, whatever the submission time.

usage: python -I build_X3.py X2b.zip SOURCE.zip out.zip      (streams the 1 GB member, no full copy in memory)
"""
import hashlib
import os
import shutil
import sys
import zipfile

base, src, out = sys.argv[1:4]
WANT = 'f05f4d5712275940'


def dqi_info(info):
    zi = zipfile.ZipInfo('dqi.kmb', date_time=info.date_time)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = info.external_attr
    return zi

with zipfile.ZipFile(base) as zb, zipfile.ZipFile(src) as zs, \
        zipfile.ZipFile(out + '.part', 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as zo:
    for info in zb.infolist():
        if info.filename == 'dqi.kmb':
            h = hashlib.sha256()
            with zs.open('dqi.kmb') as fi, zo.open(dqi_info(info), 'w',
                                                   force_zip64=True) as fo:
                while True:
                    chunk = fi.read(1 << 24)
                    if not chunk: break
                    h.update(chunk); fo.write(chunk)
            assert h.hexdigest().startswith(WANT), h.hexdigest()
        else:
            zo.writestr(info, zb.read(info.filename), compress_type=zipfile.ZIP_DEFLATED)
os.replace(out + '.part', out)
with zipfile.ZipFile(out) as z, zipfile.ZipFile(base) as zb:
    for name in sorted(z.namelist()):
        h = hashlib.sha256()
        with z.open(name) as f:
            for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
        hb = hashlib.sha256()
        with zb.open(name) as f:
            for chunk in iter(lambda: f.read(1 << 24), b''): hb.update(chunk)
        print(f'{name:32s} {h.hexdigest()[:16]}  same as X2b: {h.hexdigest() == hb.hexdigest()}')
hz = hashlib.sha256()
with open(out, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 24), b''): hz.update(chunk)
print('wrote', out, hz.hexdigest())
