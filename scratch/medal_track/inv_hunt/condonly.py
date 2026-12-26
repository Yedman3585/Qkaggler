"""Unconditional Toffolis whose target is read only under one condition bit b (that is fixed over the whole life of the
value): computing it under b would cost half (inv_hunt, 26.12).
A read: the wire as a control or phase operand (CX/CCX/CSWAP control, Z/CZ/CCZ/Z_POW, SWAP/CSWAP operand).
Life: from the CCX until the wire is reset (HMR/R); later CX/CCX writes keep the value alive.
usage: condonly.py circ.kmx degen.tsv N"""
import sys
lines = open(sys.argv[1]).read().split('\n')[23:]
w = {}
for l in open(sys.argv[2]):
    p = l.rstrip('\n').split('\t'); w[int(p[0])] = int(p[5]) / int(sys.argv[3])
ops = [l.split() for l in lines]
def wires(t): return [int(a[1:]) for a in t[1:] if a.startswith('q')]
def cbit(t): return t[t.index('if') + 1] if 'if' in t else None
# condition stack per op
stk = []; conds = []
for t in ops:
    if not t: conds.append(tuple(stk)); continue
    if t[0] == 'PUSH_CONDITION': conds.append(tuple(stk)); stk.append(t[2]); continue
    if t[0] == 'POP_CONDITION': stk.pop(); conds.append(tuple(stk)); continue
    c = cbit(t); conds.append(tuple(stk) + ((c,) if c else ()))
setat = {}  # bit -> list of ops that set/modify it
for i, t in enumerate(ops):
    if not t: continue
    if t[0] == 'HMR': setat.setdefault(t[2], []).append(i)
    if t[0] in ('BIT_INVERT', 'BS0', 'BS1'): setat.setdefault(t[1], []).append(i)
res = []
for i, t in enumerate(ops):
    if not t or t[0] != 'CCX' or conds[i]: continue
    tg = wires(t)[-1]; reads = []; end = None
    for j in range(i + 1, len(ops)):
        u = ops[j]
        if not u or u[0] in ('PUSH_CONDITION', 'POP_CONDITION', 'BIT_INVERT', 'BS0', 'BS1', 'NEG'): continue
        ws = wires(u)
        if tg not in ws: continue
        k = u[0]
        if k in ('HMR', 'R'): end = j; break
        if k == 'CCX' and ws[-1] == tg and ws[0] != tg and ws[1] != tg: continue
        if k in ('CX', 'X') and ws[-1] == tg and (k == 'X' or ws[0] != tg): continue
        reads.append(j)
    if not reads: continue
    common = set(conds[reads[0]])
    for j in reads[1:]: common &= set(conds[j])
    for b in common:
        mods = setat.get(b, [])
        last = max(reads)
        if any(i < m <= last for m in mods): continue
        if not any(m < i for m in mods): continue
        res.append((i, ' '.join(t), b, len(reads), end, w.get(i, 0)))
        break
for r in res: print(r)
print(len(res), 'candidates, weight', round(sum(r[5] for r in res), 3))
