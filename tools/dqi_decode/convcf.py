"""Model of the frontier converter as a node continued fraction on the Euclid pair (B, A mod B) with right-hand
rows (C mod B, D) reduced along, and a probe over snapshots.

usage: python convcf.py PREFIX OPS|all [NODES] [GROUPS]
State after step k: u_k, w_k (CF pair), c_k, d_k (RHS rows).  Step at node q = x^2 + x + g (root nu):
  P = (u/w)(nu), u' = w, w' = (u - P w)/q;  Pc = (c/w)(nu), c' = (c - Pc w)/q;  Pd likewise.
"""
import sys
import numpy as np
from model import read_truth, read_snaps, mul, inv, m24, inv24
from linfun import solve_linear
import cfmodel as Mdl
from padmodel import pad_poly
from convprobe import bits
from convprobe2 import polymul_rows, sqrt_rows
from convprobe3 import node_root, ev24, b24, report

SLOTS = [3169, 3257, 3134, 3302, 3727, 3671, 3792, 3592, 3431, 3519, 3384, 3977, 3552, 3921, 4054, 3854, 3633]
L = 22


def lin_of(v, t):
    """GF(2^24) value v = (lo, hi) at nu = theta + t -> linear poly a + b x with a + b nu = v."""
    return v[0] ^ mul(v[1], t), v[1]


def pl(a, b, P):
    out = mul(a[:, None], P)
    out[:, 1:] ^= mul(b[:, None], P[:, :-1])
    return out


def base(pre, ns):
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = Mdl.om_la(K, POS, VAL)
    pad = pad_poly(K)
    Lp = polymul_rows(La, pad)[:, :36]; Op = polymul_rows(Om, pad)[:, :35]
    A = sqrt_rows(Lp[:, 0::2]); B = sqrt_rows(Lp[:, 1::2]); C = sqrt_rows(Op[:, 0::2]); D = sqrt_rows(Op[:, 1::2])
    def padL(P):
        out = np.zeros((P.shape[0], L), np.int64); out[:, :P.shape[1]] = P; return out
    A, B, C, D = padL(A), padL(B), padL(C), padL(D)
    a17 = A[:, 17].copy(); c17 = C[:, 17].copy()
    Am = A ^ mul(a17[:, None], B); Cm = C ^ mul(c17[:, None], B)
    return dict(K=K, A=A, B=B, C=C, D=D, a17=a17, c17=c17, Am=Am, Cm=Cm)


def model(st, nodes, rhs_start=1, rhs_every=1):
    u, w, c, d = st['B'], st['Am'], st['Cm'], st['D']
    ok = np.ones(u.shape[0], bool)
    out = []
    for k, g in enumerate(nodes):
        t = node_root(g)
        uv, wv, cv, dv = ev24(u, t), ev24(w, t), ev24(c, t), ev24(d, t)
        nz = (wv[0] | wv[1]) != 0
        ok &= nz
        iw = inv24(wv)
        rec = dict(g=g, t=t, u=u, w=w, c=c, d=d, uv=uv, wv=wv, cv=cv, dv=dv)
        new = {}
        for nm, val, row in (('u', uv, u), ('c', cv, c), ('d', dv, d)):
            if nm != 'u' and (k < rhs_start or (k - rhs_start) % rhs_every):
                new[nm] = row
                continue
            P = m24(val, iw)
            a, b = lin_of(P, t)
            T = row ^ pl(a, b, w)
            Q, r0, r1 = Mdl.divq(T, g)
            assert not (r0[ok] | r1[ok]).any(), (g, nm)
            rec['P' + nm] = P
            new[nm] = Q
        out.append(rec)
        u, w, c, d = w, new['u'], new['c'], new['d']
    out.append(dict(g=None, u=u, w=w, c=c, d=d))
    return out, ok


def cands_for(st, steps, ok, nk):
    c = {}
    for k, rec in enumerate(steps):
        for nm in ('u', 'w', 'c', 'd'):
            P = rec[nm]
            dg = max([j for j in range(P.shape[1]) if P[:, j].any()] + [0])
            c[f'{nm}{k}'] = P[:, :dg + 1]
        if rec['g'] is None:
            break
        for nm in ('Pu', 'Pc', 'Pd', 'uv', 'wv', 'cv', 'dv'):
            if nm in rec:
                c[f'{nm}{k}'] = rec[nm]
    c['a17'] = st['a17'][:, None]; c['c17'] = st['c17'][:, None]
    return c


def main():
    pre = sys.argv[1]
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
    ops = sorted(snaps) if sys.argv[2] == 'all' else [int(v) for v in sys.argv[2].split(',')]
    nodes = [int(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] != '-' else SLOTS[:9]
    groups = sys.argv[4].split(',') if len(sys.argv) > 4 and sys.argv[4] != '-' else None
    every = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    st = base(pre, ns)
    steps, ok = model(st, nodes, 1, every)
    sel = np.flatnonzero(ok & (st['A'][:, 17] != 0))
    cd = cands_for(st, steps, ok, len(nodes))
    names = [n for n in cd if groups is None or any(n.startswith(gp) for gp in groups)]
    blocks = [(b24(cd[n]) if isinstance(cd[n], tuple) else bits(cd[n]))[sel] for n in names]
    widths = [b.shape[1] for b in blocks]
    T = np.concatenate(blocks, 1)
    print(f'shots {len(sel)}; nodes {nodes}', flush=True)
    for op in ops:
        Qb = snaps[op].T.astype(np.uint8)[sel]
        _, _, f, rank = solve_linear(Qb, T)
        print(op, f'rank {rank}', report(f, names, widths), flush=True)


if __name__ == '__main__':
    main()
