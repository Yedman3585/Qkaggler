"""Schedule anatomy of a wide chemistry loader (read-only, dumped kmx text).

For every Toffoli: kind (high cache = AND of two high-only functions, low cache, product = AND with interaction,
other), whether a high cache adds a new direction to span{1, h bits, earlier high caches} (else it is a
recomputation), and the number of "slots" holding a nonlinear high-only function at that moment, split by wire
class (work / selection / bit-6 word wires / other word wires).

    python sched.py K.kmx --npz submission.npz --k K [--lb 3] [--trace]
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

N = 1219


class Basis:
    """Incremental GF(2) basis over Python-int bit vectors (pivot = highest bit)."""

    def __init__(self):
        self.piv: dict[int, int] = {}

    def reduce(self, v: int) -> int:
        while v:
            p = v.bit_length() - 1
            b = self.piv.get(p)
            if b is None:
                return v
            v ^= b
        return 0

    def add(self, v: int) -> bool:
        v = self.reduce(v)
        if v:
            self.piv[v.bit_length() - 1] = v
            return True
        return False

    def __len__(self):
        return len(self.piv)


def parse(path):
    lines = open(path).read().splitlines()
    regs, pending = {}, []
    ops = []
    for line in lines:
        p = line.split()
        if not p:
            continue
        if p[0] == 'APPEND_TO_REGISTER':
            pending.append(int(p[1][1:]))
        elif p[0] == 'REGISTER':
            regs[p[2].strip('"')] = pending
            pending = []
        else:
            ops.append((p[0], [int(t[1:]) for t in p[1:] if t.startswith('q')]))
    return regs, ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx')
    ap.add_argument('--npz', required=True)
    ap.add_argument('--k', type=int, required=True)
    ap.add_argument('--lb', type=int, default=3)
    ap.add_argument('--trace', action='store_true')
    ap.add_argument('--reverse', action='store_true', help='start from batch k words (reverse direction)')
    a = ap.parse_args()
    lb = a.lb
    L = 1 << lb
    H = (N + L - 1) // L
    regs, ops = parse(a.kmx)
    sel = regs['selection']
    word_regs = [regs[n] for n in sorted((n for n in regs if n.startswith('word_')), key=lambda s: int(s[5:]))]
    J = len(word_regs)
    bit6 = {r[6] for r in word_regs}
    in_word = {q for r in word_regs for q in r}
    nq = 1 + max(max(q) for _, q in ops if q)
    nq = max(nq, 1 + max(in_word | set(sel)))
    with np.load(a.npz, allow_pickle=False) as z:
        words = np.asarray(z['angle_words'], dtype=np.int64)
    addr = np.arange(N)
    st = np.zeros((nq, N), dtype=np.uint8)
    for i, q in enumerate(sel):
        st[q] = (addr >> i) & 1
    kin = a.k if a.reverse else a.k - 1
    if kin >= 0 and kin * J < words.shape[1]:
        prev = np.zeros((words.shape[0], J), dtype=np.int64)
        w = words[:, kin * J:(kin + 1) * J]
        prev[:, :w.shape[1]] = w
        for j, reg in enumerate(word_regs):
            for b, q in enumerate(reg):
                st[q] = (prev[:, j] >> b) & 1
    rowpos = np.arange(H) * L  # address of (l=0, h)

    def high_vec(f):
        # f high-only? return int bitvector over h (value at l = 0), else None
        full = (N // L) * L
        F = f[:full].reshape(-1, L)
        if not (F == F[:, :1]).all():
            return None
        tail = f[full:]
        if tail.size and not (tail == tail[0]).all():
            return None
        v = f[rowpos]
        return int(''.join('1' if x else '0' for x in v[::-1]), 2) if v.any() else 0

    def low_only(f):
        full = (N // L) * L
        F = f[:full].reshape(-1, L)
        return (F == F[:1, :]).all()

    lin = Basis()
    lin.add(int('1' * H, 2))
    for i in range(lb, len(sel)):
        lin.add(high_vec(((addr >> i) & 1).astype(np.uint8)))
    lin_dim = len(lin)
    span = Basis()
    span.piv = dict(lin.piv)
    stats = Counter()
    redundant = []
    peak = (0, None)
    nccx = 0
    cls = lambda q: 'S' if q in sel else ('6' if q in bit6 else ('W' if q in in_word else 'a'))
    for n, (op, q) in enumerate(ops):
        if op == 'X':
            st[q[0]] ^= 1
        elif op == 'CX':
            st[q[1]] ^= st[q[0]]
        elif op == 'SWAP':
            st[[q[0], q[1]]] = st[[q[1], q[0]]]
        elif op in ('HMR', 'R'):
            st[q[0]] = 0
        elif op in ('CZ', 'Z', 'NEG', 'CCZ'):
            if op == 'CCZ':
                nccx += 1
            continue
        elif op == 'CCX':
            nccx += 1
            g = st[q[0]] & st[q[1]]
            hv = high_vec(g)
            if hv is not None and not g.any():
                kind = 'zero'
            elif hv is not None:
                kind = 'high'
                new = span.add(hv)
                if not new:
                    redundant.append((n, q))
                kind += '' if new else '-REDUNDANT'
            elif low_only(g):
                kind = 'low'
            else:
                kind = 'prod'
            stats[(kind, cls(q[2]))] += 1
            st[q[2]] ^= g
            # slot census: wires holding a high-only function outside span(lin)
            occ = Counter()
            for w in range(nq):
                if not st[w].any():
                    continue
                v = high_vec(st[w])
                if v is not None and lin.reduce(v):
                    occ[cls(w)] += 1
            tot = sum(occ.values())
            if tot > peak[0]:
                peak = (tot, n, dict(occ))
            if a.trace:
                print(f'{n:6d} {kind:15s} q{q[0]}{cls(q[0])} q{q[1]}{cls(q[1])} -> q{q[2]}{cls(q[2])}  '
                      f'span {len(span)-lin_dim:3d}  slots {tot:3d} {dict(occ)}')
        else:
            raise SystemExit(f'unknown op {op} at {n}')
    print(f'k {a.k}: Toffoli-like {nccx}; high span dim {len(span)} (linear {lin_dim}, caches adding {len(span)-lin_dim}, '
          f'max possible {H - lin_dim})')
    for key, c in sorted(stats.items()):
        print('  ', key, c)
    print('redundant high caches:', len(redundant), redundant[:20])
    print('peak nonlinear-high slots:', peak)


if __name__ == '__main__':
    main()
