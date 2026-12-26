"""Print sha256[:16] and size of every member of each zip given on the command line (streamed, no extraction)."""
import hashlib, sys, zipfile
for p in sys.argv[1:]:
    print('==', p)
    with zipfile.ZipFile(p) as z:
        for info in z.infolist():
            h = hashlib.sha256()
            with z.open(info) as f:
                for chunk in iter(lambda: f.read(1 << 22), b''):
                    h.update(chunk)
            print(f'  {h.hexdigest()[:16]}  {info.file_size:>12,}  {info.filename}')
