"""Copy a submission zip, replacing dfthcsos/submission.npz; print member SHA-256 prefixes of the result.

    python build_zip.py PUBLIC.zip NEW_submission.npz OUT.zip
"""
import hashlib, sys, zipfile, os
src, npz, out = sys.argv[1:4]
assert not os.path.exists(out), 'refusing to overwrite ' + out
def zinfo(info):
    z = zipfile.ZipInfo(info.filename, date_time=info.date_time)
    z.compress_type = zipfile.ZIP_DEFLATED
    return z


with zipfile.ZipFile(src) as zi, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zo:
    for info in zi.infolist():
        if info.filename == 'dfthcsos/submission.npz':
            zo.write(npz, info.filename)
        else:
            with zi.open(info) as f, zo.open(zinfo(info), 'w', force_zip64=True) as g:
                while True:
                    b = f.read(1 << 24)
                    if not b: break
                    g.write(b)
with zipfile.ZipFile(out) as z:
    for info in z.infolist():
        h = hashlib.sha256()
        with z.open(info) as f:
            for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
        print(f'{h.hexdigest()[:16]}  {info.file_size:>11}  {info.filename}')
print('zip bytes', os.path.getsize(out))
