"""Op-type anatomy of the paid HMR fix-up families of an invsqrt circuit (read-only).

    python famtypes.py CIRCUIT.kmb [--show K]        PYTHONPATH = kickmix : verifiers : tools : scratch/public_1223
"""
import argparse
from collections import Counter

import kickmix as km
from analyze_invsqrt import parse
from fixscreen import contexts, families

ap = argparse.ArgumentParser()
ap.add_argument('circuit')
ap.add_argument('--show', type=int, default=3)
a = ap.parse_args()
c = km.Circuit.from_file(a.circuit, format='kmb')
text = str(c)
lines = text.splitlines()
prog = parse(text)
ctx = contexts(prog)
fams = [f for f in families(prog, ctx) if f['weight'] > 0 and f['closed']]
shapes = Counter()
for f in fams:
    ops = tuple(sorted(Counter(prog[j][1] for j in f['family']).items()))
    shapes[ops] += 1
print(len(fams), 'paid closed families; op-type shapes:')
for s, n in shapes.most_common(12):
    print(f'  {n:3d} x {dict(s)}')
seen = set()
for f in fams:
    ops = tuple(sorted(Counter(prog[j][1] for j in f['family']).items()))
    if ops in seen or len(seen) >= a.show:
        continue
    seen.add(ops)
    lo, hi = prog[f['hmr']][0] - 1, prog[max(f['family'])][0] + 2
    print(f"--- HMR [{f['hmr']}] q{f['qubit']} b{f['bit']} weight {f['weight']}, family {len(f['family'])} instr, lines {lo}-{hi}")
    for ln in range(lo, min(hi + 1, lo + 40)):
        print('   ', lines[ln])
