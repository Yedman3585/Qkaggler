"""Print the kmx text around one HMR fix-up family of an invsqrt circuit and around its target moment (read-only).

    python showfam.py CIRCUIT.kmb FIX.json HMR_INDEX        PYTHONPATH = kickmix : verifiers : tools
"""
import json
import sys

import kickmix as km
from analyze_invsqrt import parse

circ, fixjson, hmr = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = km.Circuit.from_file(circ, format='kmb')
text = str(c)
lines = text.splitlines()
prog = parse(text)
d = json.load(open(fixjson))
fam = next(f for f in d['families'] if f['hmr'] == hmr)
hit = d['hits'][str(hmr)]
print('family', fam['bit'], 'qubit', fam['qubit'], 'end', fam['end'], 'weight', fam['weight'], 'closed', fam['closed'])
print('family instruction indices', fam['family'])
print('moment', hit['moment'], 'terms', hit['terms'])
lo = prog[hmr][0] - 2
hi = prog[max(fam['family'] + [hit['moment']])][0] + 3
idx_of_line = {p[0]: i for i, p in enumerate(prog)}
for ln in range(lo, hi + 1):
    i = idx_of_line.get(ln)
    mark = ''
    if i == hmr:
        mark = '  <-- HMR'
    elif i is not None and i in fam['family']:
        mark = '  <-- family'
    elif i == hit['moment']:
        mark = '  <-- moment (insert before)'
    print(f'{ln:7d} [{i if i is not None else "-":>6}] {lines[ln]}{mark}')
