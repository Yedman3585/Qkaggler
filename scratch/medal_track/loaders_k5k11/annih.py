"""For a loader whose high-cache span S has codim >= 1 on the full rows: the functionals phi annihilating S, and
the low profile of every output under phi (which low factors the non-cache pieces must carry).

    python annih.py K.kmx --npz submission.npz --k K
"""
import argparse
import sys

import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sched import parse

N = 1219
L = 8
HF = N // L


def gf2_nullspace(A):
    """Basis of {x : A x = 0} over GF(2)."""
    A = (np.asarray(A) % 2).astype(np.uint8).copy()
    rows, cols = A.shape
    pivcols = []
    r = 0
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0] if r < rows else []
        if len(piv) == 0:
            continue
        p = r + piv[0]
        A[[r, p]] = A[[p, r]]
        nz = np.nonzero(A[:, c])[0]
        nz = nz[nz != r]
        A[nz] ^= A[r]
        pivcols.append(c)
        r += 1
        if r == rows:
            break
    free = [c for c in range(cols) if c not in pivcols]
    basis = []
    for f in free:
        x = np.zeros(cols, dtype=np.uint8)
        x[f] = 1
        for i, pc in enumerate(pivcols):
            if A[i, f]:
                x[pc] = 1
        basis.append(x)
    return basis


def cache_span(path, words, k):
    regs, ops = parse(path)
    sel = regs['selection']
    wr = [regs[n] for n in sorted((n for n in regs if n.startswith('word_')), key=lambda s: int(s[5:]))]
    J = len(wr)
    nq = max(1 + max(max(q) for _, q in ops if q), 46)
    st = np.zeros((nq, N), dtype=np.uint8)
    addr = np.arange(N)
    for i, q in enumerate(sel):
        st[q] = (addr >> i) & 1
    if k >= 1:
        prev = words[:, (k - 1) * J:k * J]
        for j, reg in enumerate(wr):
            for b, q in enumerate(reg):
                st[q] = (prev[:, j] >> b) & 1
    full = HF * L
    vecs = [np.ones(HF, dtype=np.uint8)] + [((np.arange(HF) >> i) & 1).astype(np.uint8) for i in range(8)]
    for op, q in ops:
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
            F = g[:full].reshape(-1, L)
            if (F == F[:, :1]).all() and (g[full:] == g[full]).all():
                vecs.append(g[:full:L].copy())
            st[q[2]] ^= g
    return np.array(vecs, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx')
    ap.add_argument('--npz', required=True)
    ap.add_argument('--k', type=int, required=True)
    a = ap.parse_args()
    with np.load(a.npz) as z:
        W = np.asarray(z['angle_words'], dtype=np.int64)
    S = cache_span(a.kmx, W, a.k)
    phis = gf2_nullspace(S)
    print(f'k {a.k}: {S.shape[0]} span vectors, annihilator dim {len(phis)}')
    J = 5
    pad = np.zeros((W.shape[0], 15 * J), dtype=np.int64)
    pad[:, :W.shape[1]] = W
    cur = pad[:, a.k * J:(a.k + 1) * J]
    prev = pad[:, (a.k - 1) * J:a.k * J] if a.k else np.zeros_like(cur)
    d = cur ^ prev
    outs = [((d[:, j] >> b) & 1).astype(np.uint8) for j in range(J) for b in range(6)]
    names = {}
    for m in range(1, 256):
        f = np.array([1 if all(((l >> b) & 1) for b in range(3) if (m >> b) & 1) else 0 for l in range(8)])
    for phi in phis:
        profs = []
        for f in outs:
            F = f[:HF * L].reshape(HF, L).T
            R = F ^ F[0:1]
            p = (R @ phi) % 2  # profile over l = 0..7 (p[0] = 0)
            profs.append(''.join(map(str, p)))
        # Moebius (ANF) coefficients of each profile over l bits: which monomials of l appear
        mons = set()
        for s in profs:
            p = [int(c) for c in s]
            anf = p[:]
            for b in range(3):
                for x in range(8):
                    if x >> b & 1:
                        anf[x] ^= anf[x ^ (1 << b)]
            for x in range(1, 8):
                if anf[x]:
                    mons.add(x)
        mname = lambda x: '*'.join(f'l{b}' for b in range(3) if x >> b & 1)
        print(f'  phi with {int(phi.sum())} ones: profiles {profs}')
        print(f'  low monomials used by the profiles: {sorted(mname(x) for x in mons)}')


if __name__ == '__main__':
    main()
