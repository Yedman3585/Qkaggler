"""Compose a submission zip member by member from several source zips, with sha256 prefix checks (26.12).

usage: python -I compose.py out.zip MEMBER=SRC.zip:SHA16 [MEMBER=SRC.zip:SHA16 ...]
Every member is streamed (the 1 GB dqi.kmb is never held in memory) and written ZIP_DEFLATED; the run fails before the
final rename if any member's sha256 does not start with the given prefix.
"""
import hashlib, os, sys, zipfile

out = sys.argv[1]
spec = []
for a in sys.argv[2:]:
    name, rest = a.split('=', 1)
    src, want = rest.rsplit(':', 1)
    spec.append((name, src, want))
with zipfile.ZipFile(out + '.part', 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as zo:
    for name, src, want in spec:
        with zipfile.ZipFile(src) as zs:
            info = zs.getinfo(name)
            zi = zipfile.ZipInfo(name, date_time=info.date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = info.external_attr
            h = hashlib.sha256()
            with zs.open(info) as fi, zo.open(zi, 'w', force_zip64=True) as fo:
                for chunk in iter(lambda: fi.read(1 << 24), b''):
                    h.update(chunk); fo.write(chunk)
            assert h.hexdigest().startswith(want), (name, h.hexdigest())
            print(f'{name:28s} {h.hexdigest()[:16]}  from {os.path.basename(src)}')
os.replace(out + '.part', out)
hz = hashlib.sha256()
with open(out, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 24), b''): hz.update(chunk)
print('wrote', out, os.path.getsize(out), hz.hexdigest())
