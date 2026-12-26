"""Copy a submission zip with one member replaced (deflate); print member SHA-256 prefixes of the result.

    python replace_member.py SRC.zip MEMBER NEW_FILE OUT.zip       e.g. MEMBER = dqi.kmb
"""
import hashlib, os, sys, zipfile
src, member, new, out = sys.argv[1:5]
assert not os.path.exists(out), 'refusing to overwrite ' + out


def zinfo(info):
    z = zipfile.ZipInfo(info.filename, date_time=info.date_time)
    z.compress_type = zipfile.ZIP_DEFLATED
    return z


with zipfile.ZipFile(src) as zi, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zo:
    names = [i.filename for i in zi.infolist()]
    assert member in names, member + ' not in ' + src
    for info in zi.infolist():
        if info.filename == member:
            zo.write(new, info.filename)
        else:
            with zi.open(info) as f, zo.open(zinfo(info), 'w', force_zip64=True) as g:
                for b in iter(lambda: f.read(1 << 24), b''):
                    g.write(b)
with zipfile.ZipFile(out) as z:
    for info in z.infolist():
        h = hashlib.sha256()
        with z.open(info) as f:
            for b in iter(lambda: f.read(1 << 24), b''):
                h.update(b)
        print(f'{h.hexdigest()[:16]}  {info.file_size:>11}  {info.filename}')
print('zip bytes', os.path.getsize(out))
