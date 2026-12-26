"""Tensor-rank structure of a chemistry loader's Toffolis (read-only, works on dumped kmx text).

Every wire value is a truth table over the 1,219 addresses.  For lb low bits we view a function f as a matrix
F[l][h] (l < 2^lb, h < 1216 >> lb, the full rows only) and report its rank over GF(2) after removing the constant
row/column part, i.e. the rank of F - F[0][.] - F[.][0] + F[0][0] ("interaction rank"): 0 = separable
alpha(l)+beta(h).  For each CCX: (rank of control a, rank of control b, rank of the AND), split by where the
target lives (word register or workspace), and whether the AND is high-only / low-only.

    python loader_struct.py K.kmx [K-1 words from NPZ] --npz submission.npz --k K [--lb 3]
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

N = 1219


def rank_gf2(m: np.ndarray) -> int:
    m = m.copy() % 2
    r = 0
    rows, cols = m.shape
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i, c]:
                piv = i
                break
        if piv is None:
            continue
        m[[r, piv]] = m[[piv, r]]
        for i in range(rows):
            if i != r and m[i, c]:
                m[i] ^= m[r]
        r += 1
        if r == rows:
            break
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx')
    ap.add_argument('--npz', required=True)
    ap.add_argument('--k', type=int, required=True)
    ap.add_argument('--lb', type=int, default=3)
    ap.add_argument('--list', action='store_true', help='print every CCX')
    a = ap.parse_args()
    lb = a.lb
    L = 1 << lb
    H = 1216 >> lb
    addr = np.arange(N)
    with np.load(a.npz, allow_pickle=False) as z:
        words = np.asarray(z['angle_words'], dtype=np.int64)
    lines = open(a.kmx).read().splitlines()
    regs: dict[str, list[int]] = {}
    pending: list[int] = []
    for line in lines:
        p = line.split()
        if p and p[0] == 'APPEND_TO_REGISTER':
            pending.append(int(p[1][1:]))
        elif p and p[0] == 'REGISTER':
            regs[p[2].strip('"')] = pending
            pending = []
    sel = regs['selection']
    word_regs = [regs[n] for n in sorted((n for n in regs if n.startswith('word_')), key=lambda s: int(s[5:]))]
    J = len(word_regs)
    in_word = {q for r in word_regs for q in r}
    nq = 1 + max(int(t[1:]) for line in lines for t in line.split() if t.startswith('q') and t[1:].isdigit())
    state = np.zeros((nq, N), dtype=np.uint8)
    for i, q in enumerate(sel):
        state[q] = (addr >> i) & 1
    if a.k >= 1:
        prev = words[:, (a.k - 1) * J:a.k * J]
        for j, reg in enumerate(word_regs):
            for b, q in enumerate(reg):
                state[q] = (prev[:, j] >> b) & 1

    def irank(f: np.ndarray) -> int:
        F = f[:L * H].reshape(H, L).T.astype(np.uint8)  # F[l][h]
        G = F ^ F[0:1, :] ^ F[:, 0:1] ^ F[0, 0]
        return rank_gf2(G)

    def only(f: np.ndarray) -> str:
        F = f[:L * H].reshape(H, L).T
        if f.min() == f.max():
            return 'c'
        if (F == F[:, 0:1]).all():
            return 'l'
        if (F == F[0:1, :]).all():
            return 'h'
        return '-'

    stats = Counter()
    born: dict[int, int] = {}
    for n, line in enumerate(lines):
        p = line.split()
        if not p or p[0] in ('APPEND_TO_REGISTER', 'REGISTER', 'CZ', 'Z', 'NEG'):
            continue
        q = [int(t[1:]) for t in p[1:] if t.startswith('q')]
        op = p[0]
        if op == 'X':
            state[q[0]] ^= 1
        elif op == 'CX':
            state[q[1]] ^= state[q[0]]
        elif op == 'SWAP':
            state[[q[0], q[1]]] = state[[q[1], q[0]]]
        elif op in ('HMR', 'R'):
            state[q[0]] = 0
        elif op == 'CCX':
            fa, fb = state[q[0]], state[q[1]]
            g = fa & fb
            ra, rb, rg = irank(fa), irank(fb), irank(g)
            where = 'word' if q[2] in in_word else 'work'
            key = (where, only(g), tuple(sorted((min(ra, 9), min(rb, 9)))), min(rg, 9))
            stats[key] += 1
            if a.list:
                role = lambda x: 'W' if x in in_word else ('S' if x in sel else 'a')
                print(f'{n:6d} {where} ctrl ranks {ra:3d} {rb:3d} kinds {only(fa)}{only(fb)}  AND rank {rg:3d} {only(g)}'
                      f'  q{q[0]}{role(q[0])} q{q[1]}{role(q[1])} -> q{q[2]}{role(q[2])}')
            state[q[2]] ^= g
        else:
            raise SystemExit(f'unknown op {op} at line {n}')
    print(f'k {a.k} lb {lb}:  (target, AND-kind, control ranks, AND rank) -> count')
    for key, c in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f'  {key[0]:4s} {key[1]}  ctrl {key[2]}  AND {key[3]}   {c}')


if __name__ == '__main__':
    main()
