"""Probe the converter interior: even/odd square-root parts, the Euclid of (A, B) at infinity, Bezout preimages,
and residues at the converter's classical nodes (roots of N = x * prod_{g in MG} (x^2 + x + g)).

usage: python convprobe3.py PREFIX OPS [GROUPS]
Lambda_pad = A^2 + x B^2 (B monic deg 17), Omega_pad = C^2 + x D^2.
Euclid: r_{-1} = A, r_0 = B, r_{k+1} = r_{k-1} mod r_k (generic degrees 17 - k), cofactors r_k = s_k A + t_k B.
Bezout: P A + Q B = N C, P' A + Q' B = N D, Y = Q + x P', Z = P + Q' (G = Y^2 + x Z^2).
Only shots with a normal Euclid sequence are used.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, EXP, LOG, ORDER, DELTA, mul, inv, m24, inv24
from linfun import solve_linear
import cfmodel as Mdl
from padmodel import pad_poly
from convprobe import bits
from convprobe2 import polymul_rows, sqrt_rows, MG, interp_full, M_eval

EXPL = EXP.tolist(); LOGL = LOG.tolist()


def fm(a, b):
    return 0 if (a == 0 or b == 0) else EXPL[LOGL[a] + LOGL[b]]


def fi(a):
    return EXPL[(ORDER - LOGL[a]) % ORDER]


def deg(p):
    for i in range(len(p) - 1, -1, -1):
        if p[i]:
            return i
    return -1


def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)]


def pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= fm(x, y)
    return out


def pdivmod(a, b):
    a = list(a); db = deg(b); il = fi(b[db]); da = deg(a)
    q = [0] * max(da - db + 1, 1)
    for i in range(da, db - 1, -1):
        c = fm(a[i], il)
        if c:
            q[i - db] = c
            for j in range(db + 1):
                a[i - db + j] ^= fm(c, b[j])
    return q, a


def fixlen(p, n):
    p = list(p)[:n]
    return p + [0] * (n - len(p))


def Npoly():
    N = [0, 1]
    for g in MG:
        N = pmul(N, [g, 1, 1])
    return N


def node_root(g):
    for t in range(4096):
        if fm(t, t) ^ t == g ^ DELTA:
            return t
    raise ValueError(g)


def ev24(P, t):
    """Evaluate S x n polynomials over K at theta + t (GF(2^24))."""
    lo = np.zeros(P.shape[0], np.int64); hi = np.zeros_like(lo)
    r = (np.full_like(lo, t), np.ones_like(lo))
    for k in range(P.shape[1] - 1, -1, -1):
        lo, hi = m24((lo, hi), r)
        lo = lo ^ P[:, k]
    return lo, hi


def b24(v):
    return np.concatenate([bits(v[0][:, None]), bits(v[1][:, None])], 1)


def build_cands(pre, ns, groups=None, verbose=True):
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = Mdl.om_la(K, POS, VAL)
    pad = pad_poly(K)
    Lp = polymul_rows(La, pad)[:, :36]; Op = polymul_rows(Om, pad)[:, :35]
    A = sqrt_rows(Lp[:, 0::2]); B = sqrt_rows(Lp[:, 1::2])
    C = sqrt_rows(Op[:, 0::2]); D = sqrt_rows(Op[:, 1::2])
    assert (B[:, 17] == 1).all() and A.shape[1] == 18 and C.shape[1] == 18 and D.shape[1] == 17
    N = Npoly()
    normal = np.ones(ns, bool)
    R = [[None] * 19 for _ in range(ns)]; Qs = [[None] * 18 for _ in range(ns)]; RM = [[None] * 19 for _ in range(ns)]
    Pc = []; Qc = []; Pd = []; Qd = []; Sv = []; Tv = []
    for s in range(ns):
        a = [int(v) for v in A[s]]; b = [int(v) for v in B[s]]
        if deg(a) != 17:
            normal[s] = False
        seq = [a, b]; qs = []; ss = [[1], [0]]; ts = [[0], [1]]
        ok = deg(a) == 17
        for k in range(18):
            if not ok:
                break
            q, r = pdivmod(seq[-2], seq[-1])
            if k < 17 and deg(r) != 16 - k:
                ok = False
            qs.append(q); seq.append(r)
            ss.append(padd(ss[-2], pmul(q, ss[-1]))); ts.append(padd(ts[-2], pmul(q, ts[-1])))
            if k == 17:
                break
        if not ok or len(seq) < 19:
            normal[s] = False
            continue
        # seq: [A, B, r1..r17], r17 constant
        for k in range(1, 18):
            R[s][k] = fixlen(seq[k + 1], 18)
            il = fi(seq[k + 1][deg(seq[k + 1])])
            RM[s][k] = fixlen([fm(il, v) for v in seq[k + 1]], 18)
        for k in range(18):
            Qs[s][k] = fixlen(qs[k], 2)
        g = seq[18][0]; ig = fi(g)
        U = [fm(ig, v) for v in ss[18]]; V = [fm(ig, v) for v in ts[18]]
        Sv.append(fixlen(U, 18)); Tv.append(fixlen(V, 18))
        for rhs, Pl, Ql in ((pmul(N, [int(v) for v in C[s]]), Pc, Qc), (pmul(N, [int(v) for v in D[s]]), Pd, Qd)):
            P = pdivmod(pmul(U, rhs), b)[1]
            num = padd(rhs, pmul(P, a))
            Q, rem = pdivmod(num, b)
            assert deg(rem) < 0
            Pl.append(fixlen(P, 18)); Ql.append(fixlen(Q, 18))
    sel = np.flatnonzero(normal)
    if verbose:
        print(f'normal shots {len(sel)} of {ns}', flush=True)
    Pc, Qc, Pd, Qd, Sv, Tv = [np.array(v, np.int64) for v in (Pc, Qc, Pd, Qd, Sv, Tv)]
    Y = Qc.copy(); Y[:, 1:] ^= Pd[:, :-1]
    Z = Pc ^ Qd
    # sanity: G = Y^2 + x Z^2 equals the interpolated scan polynomial
    live = np.arange(35)[None, :] < K[:, None]
    X = np.where(live, EXP[POS % ORDER], 0); E = np.where(live, VAL, 0)
    U2 = np.ones_like(X)
    for gm in Mdl.GAMMAS:
        qv = Mdl.qeval(gm, X); U2 = mul(U2, mul(qv, qv))
    G = interp_full(K, X, mul(M_eval(X), mul(mul(E, X), U2)), pad)[sel]
    G2 = np.zeros((len(sel), 36), np.int64)
    G2[:, 0::2] ^= mul(Y, Y); G2[:, 1::2] ^= mul(Z, Z)[:, :18]
    if verbose:
        print('G == Y^2 + x Z^2:', bool((G2[:, :35] == G).all()) and not G2[:, 35:].any(), flush=True)
    cands = {}
    cands['A'] = A[sel]; cands['B'] = B[sel][:, :17]; cands['C'] = C[sel]; cands['D'] = D[sel]
    for k in range(1, 18):
        dk = 17 - k
        cands[f'r{k}'] = np.array([R[s][k][:dk + 1] for s in sel], np.int64)
        cands[f'm{k}'] = np.array([RM[s][k][:dk] for s in sel], np.int64) if dk > 0 else None
    cands = {k: v for k, v in cands.items() if v is not None}
    cands['q0'] = np.array([Qs[s][0][:1] for s in sel], np.int64)
    for k in range(1, 18):
        cands[f'q{k}'] = np.array([Qs[s][k] for s in sel], np.int64)
    cands['U'] = Sv; cands['V'] = Tv
    a17 = A[sel][:, 17]; c17 = C[sel][:, 17]; Bs = B[sel]
    cands['Amod'] = (A[sel] ^ mul(a17[:, None], Bs))[:, :17]
    cands['Cmod'] = (C[sel] ^ mul(c17[:, None], Bs))[:, :17]
    cands['a.B'] = mul(a17[:, None], Bs)[:, :17]
    cands['c.B'] = mul(c17[:, None], Bs)[:, :17]
    cands['cA+aC'] = (mul(c17[:, None], A[sel]) ^ mul(a17[:, None], C[sel]))[:, :17]
    ia = inv(a17)
    cands['C-c/a*A'] = (C[sel] ^ mul(mul(c17, ia)[:, None], A[sel]))[:, :17]
    cands['c/a'] = mul(c17, ia)[:, None]
    cands['a17'] = a17[:, None]; cands['c17'] = c17[:, None]
    cands['P'] = Pc; cands['Q'] = Qc; cands["P'"] = Pd; cands["Q'"] = Qd; cands['Y'] = Y; cands['Z'] = Z
    nodes = {g: node_root(g) for g in MG}
    polys = {'A': A[sel], 'B': B[sel], 'C': C[sel], 'D': D[sel], 'R': cands['Amod'], 'S': cands['Cmod']}
    vals = {}
    for g, t in nodes.items():
        for nm, P in polys.items():
            vals[(nm, g)] = ev24(P, t)
            cands[f'{nm}@{g}'] = vals[(nm, g)]
        for nu, de in (('A', 'B'), ('C', 'B'), ('D', 'B'), ('C', 'A'), ('D', 'A'), ('B', 'R'), ('R', 'B'), ('S', 'R'),
                       ('S', 'B'), ('D', 'R'), ('B', 'S'), ('R', 'S'), ('D', 'S'), ('S', 'D'), ('R', 'D'), ('B', 'D')):
            cands[f'{nu}/{de}@{g}'] = m24(vals[(nu, g)], inv24(vals[(de, g)]))
    for nu, de in (('A', 'B'), ('C', 'B'), ('D', 'B'), ('C', 'A'), ('D', 'A')):
        cands[f'{nu}/{de}@0'] = mul(polys[nu][:, 0], inv(polys[de][:, 0]))[:, None]
    names = [n for n in cands if groups is None or any(n.startswith(gp) for gp in groups)]
    blocks = []
    for n in names:
        v = cands[n]
        blocks.append(b24(v) if isinstance(v, tuple) else bits(v))
    widths = [b.shape[1] for b in blocks]
    return sel, names, widths, np.concatenate(blocks, 1)


def report(f, names, widths):
    out = []; o = 0
    for n, w in zip(names, widths):
        c = int(f[o:o + w].sum()); o += w
        if c:
            out.append(f'{n}:{c}/{w}')
    return ' '.join(out)


def main():
    pre = sys.argv[1]; ops = [int(v) for v in sys.argv[2].split(',')]
    groups = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
    sel, names, widths, T = build_cands(pre, ns, groups)
    for op in ops:
        Qb = snaps[op].T.astype(np.uint8)[sel]
        _, _, f, rank = solve_linear(Qb, T)
        print(op, f'rank {rank}', report(f, names, widths), flush=True)


if __name__ == '__main__':
    main()
