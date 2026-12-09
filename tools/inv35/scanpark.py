"""Scan for 'free sign' parking sites: inject k2 (= q28 ^ q26) into wire w just before op t, run the circuit in
lockstep with the original on inputs x = 1..XMAX, and look for UNDO ops >= TMIN where the difference collapses to
exactly one wire carrying the injected value.  Reports the phase change there against the per-x margin.
   scanpark.py inv.kmx ref.bin XMAX T0 T1 TMIN NPROC"""
import sys, random, os
from fractions import Fraction
from multiprocessing import Pool
import numpy as np
kmx, refp = sys.argv[1], sys.argv[2]
XMAX, T0, T1, TMIN, NPROC = (int(a) for a in sys.argv[3:8])
MODE = sys.argv[8] if len(sys.argv) > 8 else 'k2'
MASK64 = (1 << 64) - 1
def parse(line):
    tk = line.split(); cond = None
    if 'if' in tk:
        i = tk.index('if'); cond = int(tk[i + 1][1:]); tk = tk[:i]
    args, ang = [], 0
    for t in tk[1:]:
        if t[0] in 'qb': args.append(int(t[1:]))
        else:
            h = Fraction(t); ang = ((((h.numerator << 64) // h.denominator) + 1) >> 1) & MASK64
    return tk[0], args, cond, ang
P, xq = [], []
for line in open(kmx):
    tk = line.split()
    if not tk or tk[0] == 'REGISTER': continue
    if tk[0] == 'APPEND_TO_REGISTER': xq.append(int(tk[1][1:])); continue
    P.append(parse(line))
N = len(P); ALL = (1 << XMAX) - 1; NQ = 36
with open(refp, 'rb') as f:
    mx = int(np.frombuffer(f.read(8), np.uint64)[0]); target = np.frombuffer(f.read(8 * mx), np.uint64)[:XMAX].astype(object); tol = np.frombuffer(f.read(8 * mx), np.uint64)[:XMAX].astype(object)
def init():
    q = [0] * NQ
    for i, qq in enumerate(xq):
        v = 0
        for x in range(1, XMAX + 1):
            if (x >> i) & 1: v |= 1 << (x - 1)
        q[qq] = v
    return q
def tgt_of(op):
    nm, a = op[0], op[1]
    return {'X': a[:1], 'CX': a[1:2], 'CCX': a[2:3], 'SWAP': a[:2], 'CSWAP': a[1:3]}.get(nm, [])
def run(inj_t=None, inj_ops=(), tmin=None, rec_phase=False):
    rng = random.Random(7)
    S = [init(), {}, 0, [0] * XMAX, [], ALL]      # q, bits, ph, acc, stack, act
    T = None; injval = None; collapses = []
    for i in range(N + 1):
        if i == inj_t:
            T = [list(S[0]), dict(S[1]), S[2], list(S[3]), list(S[4]), S[5]]
            injval = (S[0][28] ^ S[0][26]) if MODE == 'k2' else (S[0][28] if MODE == 'k4' else S[0][26])
            for o in inj_ops: step(T, o, 0)
        if i == N: break
        op = P[i]
        r = rng.getrandbits(XMAX) if op[0] in ('R', 'HMR') else 0
        step(S, op, r)
        if T is not None:
            step(T, op, r)
            if i >= tmin:
                dq = [w for w in range(NQ) if S[0][w] != T[0][w]]
                if len(dq) == 1 and (S[0][dq[0]] ^ T[0][dq[0]]) == injval:
                    collapses.append((i, dq[0], S[2] ^ T[2], [(b - a) & MASK64 for a, b in zip(S[3], T[3])]))
                    if len(collapses) > 3: break
                elif not dq: return S, ('vanished', i)
    return S, collapses
def step(s, op, r):
    name, a, cond, ang = op
    if name == 'PUSH_CONDITION':
        s[4].append(s[5]); s[5] = s[5] & (s[1].get(cond, 0) if cond is not None else ALL); return
    if name == 'POP_CONDITION': s[5] = s[4].pop(); return
    act = s[5] & (s[1].get(cond, 0) if cond is not None else ALL)
    q = s[0]
    if name == 'X': q[a[0]] ^= act
    elif name == 'CX': q[a[1]] ^= act & q[a[0]]
    elif name == 'CCX': q[a[2]] ^= act & q[a[0]] & q[a[1]]
    elif name == 'Z': s[2] ^= act & q[a[0]]
    elif name == 'CZ': s[2] ^= act & q[a[0]] & q[a[1]]
    elif name == 'CCZ': s[2] ^= act & q[a[0]] & q[a[1]] & q[a[2]]
    elif name == 'SWAP': t = (q[a[0]] ^ q[a[1]]) & act; q[a[0]] ^= t; q[a[1]] ^= t
    elif name == 'CSWAP': t = (q[a[1]] ^ q[a[2]]) & act & q[a[0]]; q[a[1]] ^= t; q[a[2]] ^= t
    elif name in ('R', 'HMR'):
        s[2] ^= act & q[a[0]] & r; q[a[0]] &= ~act
        if name == 'HMR': s[1][a[1]] = (s[1].get(a[1], 0) & ~act) | (r & act)
    elif name == 'BIT_INVERT': s[1][a[0]] = s[1].get(a[0], 0) ^ act
    elif name == 'BIT_STORE0': s[1][a[0]] = s[1].get(a[0], 0) & ~act
    elif name == 'BIT_STORE1': s[1][a[0]] = s[1].get(a[0], 0) | act
    elif name == 'NEG': s[2] ^= act
    elif name == 'Z_POW':
        m = act & q[a[0]]; acc = s[3]
        while m:
            low = m & -m; i = low.bit_length() - 1; acc[i] = (acc[i] + ang) & MASK64; m ^= low
# baseline error per x (phase - target) for the margin check
def baseline():
    S, _ = run(tmin=N + 1)
    err = []
    for i in range(XMAX):
        th = (S[3][i] + ((S[2] >> i) & 1) * (1 << 63)) & MASK64
        e = (th - int(target[i])) & MASK64
        err.append(e - (1 << 64) if e >= (1 << 63) else e)
    return err
ERR = None
def job(c):
    t, w = c
    inj = [('CX', [28, w], None, 0), ('CX', [26, w], None, 0)] if MODE == 'k2' else ([('CX', [28, w], None, 0)] if MODE == 'k4' else [('CX', [26, w], None, 0)])
    _, res = run(inj_t=t, inj_ops=inj, tmin=TMIN)
    if isinstance(res, tuple): return (t, w, 'vanished', res[1])
    if not res: return (t, w, 'no-collapse', None)
    i, wq, dph, dacc = res[0]
    worst = 0.0; bad = 0
    for x in range(XMAX):
        dlt = dacc[x] + (((dph >> x) & 1) << 63)
        dlt &= MASK64
        if dlt >= (1 << 63): dlt -= 1 << 64
        if dlt == 0: continue
        e = ERR[x] + dlt; ratio = abs(e) / int(tol[x]); worst = max(worst, ratio)
        if ratio > 1: bad += 1
    return (t, w, 'collapse', (i, wq, bad, worst))
if __name__ == '__main__':
    ERR = baseline()
    cands = []
    if MODE == 'k3test': cands = [(3921, 29)]
    for t in (range(T0, T1) if MODE in ('k2', 'k4') else []):
        for w in tgt_of(P[t - 1]):
            if w not in (26, 28, 32, 33): cands.append((t, w))
    print(f'{len(cands)} candidates', flush=True)
    with Pool(NPROC, initializer=lambda e: globals().__setitem__('ERR', e), initargs=(ERR,)) as pool:
        for r in pool.imap_unordered(job, cands, chunksize=4):
            if r[2] != 'no-collapse': print(r, flush=True)
    print('done', flush=True)
