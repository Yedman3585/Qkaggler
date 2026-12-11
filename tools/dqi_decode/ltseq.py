"""Print the components of lintrack blocks in op order inside [OPLO, OPHI).

usage: python ltseq.py FILE.bin OPLO OPHI
Each line: first op, T, dimX, dimY, and for small components the qubits of the Toffoli targets.
"""
import sys
from ltblocks import load, segment
from ltcomp import components, spans

path, lo, hi = sys.argv[1], int(float(sys.argv[2])), int(float(sys.argv[3]))
nq, nvars, recs = load(path)
out = []
for blk in segment(nq, recs):  # product variables are numbered globally, so segment the whole file
    if not (lo <= blk['op0'] < hi):
        continue
    for ts in components(nq, recs, blk):
        dx, dy = spans(recs, ts)
        out.append((recs[ts[0]][0], len(ts), dx, dy, sorted({recs[t][4] for t in ts})))
out.sort()
tot = 0
for op, n, dx, dy, tg in out:
    tot += n
    print(f'{op:>10} {n:5d} ({dx:3d},{dy:3d})  cum {tot:6d}  targets {tg[:8]}{"..." if len(tg) > 8 else ""}')
