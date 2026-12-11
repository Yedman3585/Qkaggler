"""Dump every component of lintrack blocks as a TSV line: op0, T, dimX, dimY, ntargets, first_target.

usage: python ltdump.py OUT.tsv FILE1.bin [FILE2.bin ...]
"""
import sys
from ltblocks import load, segment
from ltcomp import components, spans

out = open(sys.argv[1], 'w')
for f in sys.argv[2:]:
    nq, nvars, recs = load(f)
    for blk in segment(nq, recs):
        for ts in components(nq, recs, blk):
            dx, dy = spans(recs, ts)
            tg = sorted({recs[t][4] for t in ts})
            out.write(f'{recs[ts[0]][0]}\t{len(ts)}\t{dx}\t{dy}\t{len(tg)}\t{tg[0]}\n')
out.close()
