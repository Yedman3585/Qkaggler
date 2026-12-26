"""replops (26.12): copy an invsqrt kmx with chosen ops replaced (indices as in blockdep.parse).

    python replops.py in.kmx out.kmx IDX=TEXT [IDX=TEXT ...]      TEXT may hold several ops joined by ';' ('' deletes)
The original text of every replaced op is printed, so a wrong index is visible.
"""
import sys
src, dst = sys.argv[1], sys.argv[2]
rep = {}
for t in sys.argv[3:]:
    k, v = t.split('=', 1)
    rep[int(k)] = [s.strip() for s in v.split(';') if s.strip()]
k = 0
out = []
for line in open(src):
    f = line.split()
    if not f or f[0] in ('APPEND_TO_REGISTER', 'REGISTER'):
        out.append(line)
        continue
    if k in rep:
        print(f'op {k}: {line.strip()!r} -> {rep[k]}')
        out.extend(s + '\n' for s in rep[k])
    else:
        out.append(line)
    k += 1
open(dst, 'w').write(''.join(out))
