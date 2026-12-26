"""Angle 2 screen: Toffolis whose product is used only by phase gates before it is erased (scratch, 25.12).

For every CCX a b t: the lifetime of the new value of t runs to the next op that writes t.  Classify the reads of t
in that lifetime.  Report the CCX whose reads are only Z / Z_POW (any angle) / CZ / CCZ, with the terminating op,
and whether t was fresh (last write before the CCX was HMR/R or never written).
    python phaseonly.py circuit.kmx
"""
import sys
from collections import Counter
from kmxops import parse, writes, reads

ops, regs = parse(sys.argv[1])
n = len(ops)
last_write = {}
fresh_at = {}
for op in ops:
    for w in writes(op):
        pass
# forward pass: for each op index, who wrote each qubit last
lw = {}
res = []
for i, op in enumerate(ops):
    if op['name'] in ('CCX',):
        t = op['q'][2]
        prev = lw.get(t)
        fresh = prev is None or ops[prev]['name'] in ('HMR', 'R')
        # scan forward
        rds = []
        end = None
        for j in range(i + 1, n):
            o = ops[j]
            if t in reads(o) and o['name'] != 'HMR':
                rds.append(j)
            if t in writes(o):
                end = j
                break
        kinds = Counter()
        for j in rds:
            o = ops[j]
            nm = o['name']
            if nm == 'Z_POW':
                kinds['ZPOW:' + o['ang'][:6]] += 1
            elif nm in ('CX', 'CCX', 'CSWAP', 'SWAP'):
                kinds['ctl:' + nm] += 1
            else:
                kinds[nm] += 1
        phase_only = all(not k.startswith('ctl') for k in kinds)
        res.append((i, op, fresh, end, kinds, phase_only))
    for w in writes(op):
        lw[w] = i

po = [r for r in res if r[5]]
print('CCX', len(res), 'phase-only lifetimes', len(po))
cnt = Counter()
for i, op, fresh, end, kinds, _ in po:
    endn = ops[end]['name'] if end is not None else 'END'
    key = (fresh, endn, tuple(sorted(kinds.items())))
    cnt[key] += 1
for k, v in cnt.most_common(60):
    print(v, k)
print()
for i, op, fresh, end, kinds, _ in po:
    if any(k.startswith('ZPOW') for k in kinds):
        endn = ops[end]['line'] if end is not None else 'END'
        print(i, op['line'], 'depth', op['depth'], 'fresh', fresh, 'end', end, endn, dict(kinds))
