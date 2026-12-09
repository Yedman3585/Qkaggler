"""Lockstep exact simulation (python big-int bitsets over inputs x = 1..XMAX) of a kmx circuit with and without
inserted ops.  Same HMR outcomes in both runs.  Reports where the two states differ and whether final values and
phases agree.
   diffsim.py inv.kmx XMAX 'POS:OPTEXT;POS:OPTEXT' [watch_q]
POS = original op index; the inserted op goes right BEFORE that original op."""
import sys, random
from fractions import Fraction
kmx, XMAX = sys.argv[1], int(sys.argv[2])
ins = {}
for spec in [s for s in sys.argv[3].split(';') if s]:
    p, t = spec.split(':', 1); ins.setdefault(int(p), []).append(t.strip())
watch = int(sys.argv[4]) if len(sys.argv) > 4 else None
MASK64 = (1 << 64) - 1
def parse(line):
    tk = line.split()
    cond = None
    if 'if' in tk:
        i = tk.index('if'); cond = int(tk[i + 1][1:]); tk = tk[:i]
    args, ang = [], None
    for t in tk[1:]:
        if t[0] in 'qb': args.append(int(t[1:]))
        else:
            h = Fraction(t); ang = ((((h.numerator << 64) // h.denominator) + 1) >> 1) & MASK64
    return tk[0], args, cond, ang
ops = []; xq = []
for line in open(kmx):
    tk = line.split()
    if not tk: continue
    if tk[0] == 'APPEND_TO_REGISTER': xq.append(int(tk[1][1:])); continue
    if tk[0] == 'REGISTER': continue
    ops.append(line)
ALL = (1 << XMAX) - 1
nq = 64
def init():
    q = [0] * nq
    for i, qq in enumerate(xq):
        v = 0
        for x in range(1, XMAX + 1):
            if (x >> i) & 1: v |= 1 << (x - 1)
        q[qq] = v
    return q
class St:
    def __init__(s): s.q = init(); s.b = {}; s.ph = 0; s.acc = [0] * XMAX; s.stack = []; s.act = ALL
def step(s, op, rng_bits):
    name, a, cond, ang = op
    if name == 'PUSH_CONDITION':
        s.stack.append(s.act); s.act &= s.b.get(cond, 0) if cond is not None else ALL; return
    if name == 'POP_CONDITION': s.act = s.stack.pop(); return
    act = s.act & (s.b.get(cond, 0) if cond is not None else ALL)
    q = s.q
    if name == 'X': q[a[0]] ^= act
    elif name == 'CX': q[a[1]] ^= act & q[a[0]]
    elif name == 'CCX': q[a[2]] ^= act & q[a[0]] & q[a[1]]
    elif name == 'Z': s.ph ^= act & q[a[0]]
    elif name == 'CZ': s.ph ^= act & q[a[0]] & q[a[1]]
    elif name == 'CCZ': s.ph ^= act & q[a[0]] & q[a[1]] & q[a[2]]
    elif name == 'SWAP': t = (q[a[0]] ^ q[a[1]]) & act; q[a[0]] ^= t; q[a[1]] ^= t
    elif name == 'CSWAP': t = (q[a[1]] ^ q[a[2]]) & act & q[a[0]]; q[a[1]] ^= t; q[a[2]] ^= t
    elif name in ('R', 'HMR'):
        r = rng_bits
        s.ph ^= act & q[a[0]] & r; q[a[0]] &= ~act
        if name == 'HMR': s.b[a[1]] = (s.b.get(a[1], 0) & ~act) | (r & act)
    elif name == 'BIT_INVERT': s.b[a[0]] = s.b.get(a[0], 0) ^ act
    elif name == 'BIT_STORE0': s.b[a[0]] = s.b.get(a[0], 0) & ~act
    elif name == 'BIT_STORE1': s.b[a[0]] = s.b.get(a[0], 0) | act
    elif name == 'NEG': s.ph ^= act
    elif name == 'Z_POW':
        m = act & q[a[0]]
        while m:
            low = m & -m; i = low.bit_length() - 1; s.acc[i] = (s.acc[i] + ang) & MASK64; m ^= low
P = [parse(l) for l in ops]
INS = {p: [parse(t) for t in v] for p, v in ins.items()}
rng = random.Random(7)
A, B = St(), St()
first_diff = None; last = []
hist = []
injval = None
for i, op in enumerate(P):
    for e in INS.get(i, []):
        if injval is None and watch is not None: injval = A.q[watch]
        step(B, e, rng.getrandbits(XMAX))
    r = rng.getrandbits(XMAX) if op[0] in ('R', 'HMR') else 0
    step(A, op, r); step(B, op, r)
    dq = [qq for qq in range(nq) if A.q[qq] != B.q[qq]]
    if dq and first_diff is None: first_diff = i
    hist.append(dq)
    if watch is not None and len(dq) == 1:
        d = A.q[dq[0]] ^ B.q[dq[0]]
        if d == injval: last.append((i, dq[0]))
for e in INS.get(len(P), []): step(B, e, rng.getrandbits(XMAX))
fin = [qq for qq in range(nq) if A.q[qq] != B.q[qq]]
xs_ok = all(A.q[qq] == (B.q[qq]) for qq in range(nq))
print('first diff after op', first_diff, '| final differing wires', fin)
ndq = [len(h) for h in hist]
import itertools
segs = []
for k, g in itertools.groupby(enumerate(ndq), key=lambda t: t[1]):
    g = list(g); segs.append((g[0][0], g[-1][0], k))
print('diff-wire count segments (first 40 changes after first diff):')
print('  ' + ', '.join(f'{a}-{b}:{k}' for a, b, k in segs if first_diff is not None and b >= first_diff)[:3000])
if watch is not None:
    print('ops where the difference is exactly the watched value on one wire:', last[:5], '...', last[-5:], len(last))
phase_ok = (A.ph == B.ph) and (A.acc == B.acc)
print('final phase identical:', phase_ok, '| sign diffs', bin(A.ph ^ B.ph).count('1'), '| rot diffs', sum(1 for u, v in zip(A.acc, B.acc) if u != v))
