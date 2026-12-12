"""Find an unknown classical multiplier F (deg <= DF) such that a Bezout-solution component for F is GF(2)-affine in
the qubits at a snapshot.  The component is K-linear in F, so 'affine' is a GF(2)-linear condition on F's bits.

usage: python findF.py PREFIX OP KIND [DF] [NSHOTS]
KIND: Pr  (P with P r1 + Q B = F Cm, i.e. P = F Cm / r1 mod B)      Pdr (same with D)
      Qr  (Q = (F Cm - P r1)/B)   Qdr
      PA  (P with P A + Q B = F C)   PdA   QA   QdA
"""
import sys
import numpy as np
from model import read_snaps, mul
from convprobe import bits
from convprobe3 import pmul, pdivmod, padd, deg, fixlen, fi, fm
import convcf


def residual_solver(Qb):
    """Row-reduce [Qb | 1]; return a function mapping target columns (ns x m uint8) to residual rows."""
    ns, n = Qb.shape
    A = np.concatenate([Qb, np.ones((ns, 1), np.uint8)], 1)
    P = np.packbits(A, axis=1, bitorder='little'); nb = P.shape[1]
    P = np.concatenate([P, np.zeros((ns, (-nb) % 8), np.uint8)], 1).view(np.uint64).copy()
    ops = []  # sequence of (pivot_row, mask_rows) after swaps
    perm = np.arange(ns)
    def bit(rows, c): return (rows[:, c >> 6] >> np.uint64(c & 63)) & np.uint64(1)
    row = 0
    for c in range(n + 1):
        col = bit(P[row:], c)
        hits = np.flatnonzero(col)
        if not len(hits): continue
        r = row + hits[0]
        if r != row:
            P[[row, r]] = P[[r, row]]; perm[[row, r]] = perm[[r, row]]
            ops.append(('swap', row, r))
        mask = bit(P, c).astype(bool); mask[row] = False
        P[mask] ^= P[row]
        ops.append(('xor', row, np.flatnonzero(mask)))
        row += 1
        if row == ns: break
    rank = row
    def apply(T):
        X = T.copy()
        for op in ops:
            if op[0] == 'swap':
                _, a, b = op; X[[a, b]] = X[[b, a]]
            else:
                _, r, idx = op; X[idx] ^= X[r]
        return X[rank:]
    return apply, rank


def nullspace(M):
    M = M.copy() % 2; m, n = M.shape
    piv = []; r = 0
    for c in range(n):
        h = np.flatnonzero(M[r:, c])
        if not len(h): continue
        p = r + h[0]
        if p != r: M[[r, p]] = M[[p, r]]
        rows = np.flatnonzero(M[:, c]); rows = rows[rows != r]
        M[rows] ^= M[r]
        piv.append(c); r += 1
        if r == m: break
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = np.zeros(n, np.uint8); v[f] = 1
        for i, c in enumerate(piv):
            v[c] = M[i, f]
        basis.append(v)
    return basis


def main():
    pre, op, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    DF = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    NS = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
    st = convcf.base(pre, ns)
    Am, A, B, C, D = st['Am'], st['A'], st['B'], st['C'], st['D']
    Cm = st['Cm']
    rbasis = kind.endswith('r')
    usesD = kind.startswith('Pd') or kind.startswith('Qd')
    wantQ = kind.startswith('Q')
    combo = kind[0] in 'YZ'
    sel = []; comps = []  # comps[s][i] = component for F = x^i
    for s in range(ns):
        if len(sel) >= NS: break
        a = [int(v) for v in (Am[s, :17] if rbasis else A[s, :18])]; b = [int(v) for v in B[s, :18]]
        if deg(a) != (16 if rbasis else 17): continue
        r0, r1 = b, a; s0, s1 = [0], [1]
        while deg(r1) > 0:
            qq, rr = pdivmod(r0, r1)
            r0, r1 = r1, rr; s0, s1 = s1, padd(s0, pmul(qq, s1))
        if deg(r1) != 0: continue
        ig = fi(r1[0]); U = [fm(ig, v) for v in s1]
        rc = [int(v) for v in (Cm[s, :17] if rbasis else C[s, :18])]
        rd = [int(v) for v in D[s, :17]]
        rhs0 = rd if usesD else rc
        row = []
        for i in range(DF + 1):
            if combo:
                sol = []
                for r0_ in (rc, rd):
                    rhs = [0] * i + r0_
                    P = pdivmod(pmul(U, rhs), b)[1]
                    Qp, rem = pdivmod(padd(rhs, pmul(P, a)), b)
                    sol.append((P, Qp))
                (Pc, Qc), (Pd, Qd) = sol
                v = padd(Qc, [0] + Pd) if kind[0] == 'Y' else padd(Pc, Qd)
                row.append(fixlen(v, 19))
                continue
            rhs = [0] * i + rhs0
            P = pdivmod(pmul(U, rhs), b)[1]
            if wantQ:
                Qp, rem = pdivmod(padd(rhs, pmul(P, a)), b)
                row.append(fixlen(Qp, 19))
            else:
                row.append(fixlen(P, 19))
        sel.append(s); comps.append(row)
    sel = np.array(sel); comps = np.array(comps, np.int64)  # S x (DF+1) x 18
    dg = max([j for j in range(19) if comps[:, :, j].any()] + [0]); comps = comps[:, :, :dg + 1]
    ncoef = dg + 1
    Qb = snaps[op].T.astype(np.uint8)[sel]
    apply, rank = residual_solver(Qb)
    print(f'shots {len(sel)} rank {rank} ncoef {ncoef}', flush=True)
    # columns: for each (i, b) -> bits of beta_b * comp_i  (ncoef*12 bits)
    cols = []
    for i in range(DF + 1):
        for b in range(12):
            cols.append(bits(mul(comps[:, i, :], 1 << b)))
    T = np.concatenate(cols, 1)  # S x ((DF+1)*12*ncoef*12)
    R = apply(T)  # (S-rank) x ...
    nv = (DF + 1) * 12; w = ncoef * 12
    R = R.reshape(R.shape[0], nv, w).transpose(0, 2, 1).reshape(-1, nv)
    R = R[R.any(1)]
    print('constraints', R.shape, flush=True)
    ns_ = nullspace(R[:20000] if R.shape[0] > 20000 else R)
    print('nullspace dim', len(ns_), flush=True)
    for v in ns_[:6]:
        F = [int(sum(int(v[i * 12 + b]) << b for b in range(12))) for i in range(DF + 1)]
        print('F =', F)


if __name__ == '__main__':
    main()
