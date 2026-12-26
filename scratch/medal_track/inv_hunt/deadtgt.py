"""Toffoli targets whose next read is an HMR (the product only feeds a fix-up phase) (inv_hunt, 26.12).
A read: wire used as a control (CX/CCX/CSWAP/CZ/CCZ), swapped (SWAP/CSWAP target), phased (Z/Z_POW/CZ/CCZ) or HMR.
usage: deadtgt.py circ.kmx degen.tsv N"""
import sys
lines = open(sys.argv[1]).read().split('\n')[23:]
w = {}
for l in open(sys.argv[2]):
    p = l.rstrip('\n').split('\t'); w[int(p[0])] = int(p[5]) / int(sys.argv[3])
ops = [l.split() for l in lines]
def wires(t):
    return [int(a[1:]) for a in t[1:] if a.startswith('q')]
res = []
for i, t in enumerate(ops):
    if not t or t[0] not in ('CCX', 'CSWAP'): continue
    tg = wires(t)[-1] if t[0] == 'CCX' else None
    if tg is None: continue
    j = i + 1; why = None
    while j < len(ops):
        u = ops[j]
        if u and u[0] not in ('PUSH_CONDITION', 'POP_CONDITION', 'BIT_INVERT', 'NEG', 'BS0', 'BS1'):
            ws = wires(u)
            if tg in ws:
                k = u[0]
                if k == 'HMR': why = 'HMR'
                elif k in ('CX', 'X') and ws[-1] == tg and (k == 'X' or ws[0] != tg): j += 1; continue
                elif k == 'CCX' and ws[-1] == tg: why = 'CCX-again'
                else: why = 'read:' + k
                break
        j += 1
    if why in ('HMR', 'CCX-again'): res.append((i, ' '.join(t), why, j, ' '.join(ops[j]) if j < len(ops) else '', w.get(i, 0)))
for r in res: print(r)
print(len(res), 'candidates, weight', round(sum(r[5] for r in res), 3))
