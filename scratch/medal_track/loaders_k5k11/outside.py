"""Which Toffolis of a loader supply h-directions outside the high-cache span S (full rows h <= 151, lb = 3).

For each Toffoli result r: rows r_l(h) = r(l,h) ^ r(0,h), l = 1..7, reduced modulo span(S restricted to full rows,
constant).  Prints the Toffolis whose reduced rows are nonzero, with the control wires' classes and ranks, and the
total rank of all reduced rows (the directions the cubic terms supply).

    python outside.py K.kmx --npz submission.npz --k K
"""
import argparse
import sys

import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sched import Basis, parse
from moderank import rank_gf2

N = 1219
L = 8
HF = N // L  # 152 full rows


def tovec(v):
    v = np.asarray(v, dtype=np.uint8)
    return int.from_bytes(np.packbits(v[::-1]).tobytes(), 'big') >> ((-len(v)) % 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx')
    ap.add_argument('--npz', required=True)
    ap.add_argument('--k', type=int, required=True)
    a = ap.parse_args()
    regs, ops = parse(a.kmx)
    sel = regs['selection']
    wr = [regs[n] for n in sorted((n for n in regs if n.startswith('word_')), key=lambda s: int(s[5:]))]
    J = len(wr)
    bit6 = [r[6] for r in wr]
    inword = {q for r in wr for q in r}
    nq = max(1 + max(max(q) for _, q in ops if q), 46)
    with np.load(a.npz) as z:
        words = np.asarray(z['angle_words'], dtype=np.int64)
    addr = np.arange(N)
    st = np.zeros((nq, N), dtype=np.uint8)
    for i, q in enumerate(sel):
        st[q] = (addr >> i) & 1
    if a.k >= 1:
        prev = words[:, (a.k - 1) * J:a.k * J]
        for j, reg in enumerate(wr):
            for b, q in enumerate(reg):
                st[q] = (prev[:, j] >> b) & 1
    full = HF * L

    def is_high(f):
        F = f[:full].reshape(-1, L)
        return (F == F[:, :1]).all() and (f[full:] == f[full]).all()

    def rows(f):
        F = f[:full].reshape(HF, L).T  # [l][h]
        return [tovec(F[l] ^ F[0]) for l in range(1, L)]

    def irank(f):
        F = f[:full].reshape(HF, L).T
        T = F ^ F[0:1, :] ^ F[:, 0:1] ^ F[0, 0]
        return rank_gf2(T)

    S = Basis()
    S.add(tovec(np.ones(HF, dtype=np.uint8)))
    for i in range(3, 11):
        S.add(tovec((np.arange(HF) >> (i - 3)) & 1))
    toff = []
    cls = lambda q: 'S' if q in sel else ('6' if q in bit6 else ('W' if q in inword else 'a'))
    for n, (op, q) in enumerate(ops):
        if op == 'X':
            st[q[0]] ^= 1
        elif op == 'CX':
            st[q[1]] ^= st[q[0]]
        elif op == 'SWAP':
            st[[q[0], q[1]]] = st[[q[1], q[0]]]
        elif op in ('HMR', 'R'):
            st[q[0]] = 0
        elif op == 'CCX':
            g = st[q[0]] & st[q[1]]
            if is_high(g):
                S.add(tovec(g[:full:L]))
                kind = 'high'
            else:
                kind = 'other'
            toff.append((n, q, kind, g.copy(), irank(st[q[0]]), irank(st[q[1]])))
            st[q[2]] ^= g
    print(f'S (full rows) dim {len(S)}')
    allred = Basis()
    tot = 0
    for n, q, kind, g, ra, rb in toff:
        if kind == 'high':
            continue
        red = [S.reduce(r) for r in rows(g)]
        rb_ = Basis()
        for r in red:
            rb_.add(r)
        if len(rb_):
            new = sum(allred.add(r) for r in red)
            tot += new
            print(f'  op {n:6d} q{q[0]}{cls(q[0])} q{q[1]}{cls(q[1])} -> q{q[2]}{cls(q[2])}  ctrl ranks {ra} {rb}  '
                  f'outside-S rank {len(rb_)}  new to union {new}')
    print(f'union of outside-S directions: {len(allred)}  (S dim {len(S)} + union = {len(S) + len(allred)} of {HF})')


if __name__ == '__main__':
    main()
