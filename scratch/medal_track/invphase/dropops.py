"""dropops (26.12): copy an invsqrt kmx text with some operations removed (indices as in blockdep.parse, i.e. counting
every line except APPEND_TO_REGISTER/REGISTER).

    python dropops.py in.kmx out.kmx IDX [IDX ...]
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
drop = {int(t) for t in sys.argv[3:]}
k = 0
out = []
for line in open(src):
    f = line.split()
    if f and f[0] in ('APPEND_TO_REGISTER', 'REGISTER'):
        out.append(line)
        continue
    if not f:
        out.append(line)
        continue
    if k in drop:
        print('drop', k, line.strip())
    else:
        out.append(line)
    k += 1
open(dst, 'w').write(''.join(out))
