"""Compare two loaders by the multiset of AND functions their Toffolis compute (value of a&b over the 1,219
addresses, forward direction), and print the Toffolis present in only one of them with their kind and time.

    python anddiff.py OLD.kmx NEW.kmx --npz submission.npz --k K
"""
import argparse
import hashlib
from collections import Counter, defaultdict

import numpy as np
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sched import parse

N = 1219
L = 8


def irank(f):
    from moderank import rank_gf2
    Hf = N // L
    F = f[:Hf * L].reshape(Hf, L).T
    T = F ^ F[0:1, :] ^ F[:, 0:1] ^ F[0, 0]
    return rank_gf2(T)


def run(path, words, k):
    regs, ops = parse(path)
    sel = regs['selection']
    wr = [regs[n] for n in sorted((n for n in regs if n.startswith('word_')), key=lambda s: int(s[5:]))]
    J = len(wr)
    nq = 1 + max(max(q) for _, q in ops if q)
    st = np.zeros((max(nq, 46), N), dtype=np.uint8)
    addr = np.arange(N)
    for i, q in enumerate(sel):
        st[q] = (addr >> i) & 1
    if k >= 1:
        prev = words[:, (k - 1) * J:k * J]
        for j, reg in enumerate(wr):
            for b, q in enumerate(reg):
                st[q] = (prev[:, j] >> b) & 1
    res = []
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
            h = hashlib.sha1(np.packbits(g).tobytes()).hexdigest()[:12]
            res.append((h, n, q, g.copy(), irank(st[q[0]]), irank(st[q[1]]), irank(g)))
            st[q[2]] ^= g
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--npz', required=True)
    ap.add_argument('--k', type=int, required=True)
    a = ap.parse_args()
    with np.load(a.npz) as z:
        words = np.asarray(z['angle_words'], dtype=np.int64)
    A = run(a.old, words, a.k)
    B = run(a.new, words, a.k)
    ca = Counter(x[0] for x in A)
    cb = Counter(x[0] for x in B)
    only_a = ca - cb
    only_b = cb - ca
    print(f'old {len(A)} Toffolis, new {len(B)}; common AND values {sum((ca & cb).values())}; only old {sum(only_a.values())}; only new {sum(only_b.values())}')
    for name, X, only in (('OLD', A, only_a), ('NEW', B, only_b)):
        left = Counter(only)
        for h, n, q, g, ra, rb, rg in X:
            if left[h] > 0:
                left[h] -= 1
                print(f'  {name} op {n:6d} q{q[0]} q{q[1]} -> q{q[2]}  ctrl ranks {ra} {rb}  AND rank {rg}  ones {int(g.sum())}')


if __name__ == '__main__':
    main()
