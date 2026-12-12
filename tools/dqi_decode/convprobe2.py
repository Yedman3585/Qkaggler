"""Test the decoded converter interface at snapshots: padded monic locator, padded evaluator, scan value polynomial.

usage: python convprobe2.py PREFIX OPS
Candidates (35 K-coefficients each, 420 bits), affine in the qubits over all shots:
  Lp   Lambda_pad = Lambda * x^[K even] * prod q_TAIL (monic degree 35, coefficients 0..34)
  Op   Omega_pad = Omega * pad (degree <= 34)
  G    the scan value polynomial: G(X_j) = M(X_j) c_j at the error positions, 0 at the padding roots,
       M = (x * prod_{g in MG} (x^2 + x + g))^2, c_j = e_j X_j U(X_j)
  sqrtG  coefficient-wise square root of G
"""
import sys
import numpy as np
from model import read_truth, read_snaps, EXP, ORDER, mul, inv, LOG
from linfun import solve_linear
import cfmodel as Mdl
from padmodel import pad_poly, pad_eval_at
from convprobe import bits

MG = [3168, 3256, 3340, 3341, 3540, 3541, 3594]


def M_eval(X):
    v = X.copy()
    for g in MG:
        v = mul(v, mul(X, X) ^ X ^ g)
    return mul(v, v)


def polymul_rows(A, B):
    out = np.zeros((A.shape[0], A.shape[1] + B.shape[1] - 1), np.int64)
    for i in range(A.shape[1]):
        out[:, i:i + B.shape[1]] ^= mul(A[:, i][:, None], B)
    return out


def interp_full(K, X, W, pad):
    """Interpolant of degree <= 34 through (X_j, W_j) for the K error positions and 0 at the padding roots:
    G = pad * H, H = interp of W_j / pad(X_j) (degree < K)."""
    from convprobe import interp
    live = np.arange(35)[None, :] < K[:, None]
    PX = pad_eval_at(K, X)
    H = interp(X, mul(W, inv(np.where(live, PX, 1))), live)
    return polymul_rows(pad, H)[:, :35]


def sqrt_rows(A):
    return np.where(A == 0, 0, EXP[(LOG[A] * 2048) % ORDER])


def main():
    pre = sys.argv[1]; ops = [int(v) for v in sys.argv[2].split(',')]
    nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
    Om, La = Mdl.om_la(K, POS, VAL)
    pad = pad_poly(K)
    Lp = polymul_rows(La, pad)
    Op = polymul_rows(Om, pad)
    live = np.arange(35)[None, :] < K[:, None]
    X = np.where(live, EXP[POS % ORDER], 0); E = np.where(live, VAL, 0)
    U = np.ones_like(X)
    for g in Mdl.GAMMAS:
        qv = Mdl.qeval(g, X); U = mul(U, mul(qv, qv))
    C = mul(mul(E, X), U)
    G = interp_full(K, X, mul(M_eval(X), C), pad)
    deg = np.array([max([k for k in range(Lp.shape[1]) if Lp[s, k]]) for s in range(ns)])
    print('Lambda_pad degree 35 on all shots:', bool((deg == 35).all()))
    cands = {'Lp': Lp[:, :35], 'Op': Op[:, :35], 'G': G, 'sqrtG': sqrt_rows(G), 'sqrtLp': sqrt_rows(Lp[:, :35]),
             'sqrtOp': sqrt_rows(Op[:, :35])}
    names = list(cands)
    T = np.concatenate([bits(cands[n]) for n in names], 1)
    for op in ops:
        Q = snaps[op].T.astype(np.uint8)
        _, _, f, rank = solve_linear(Q, T)
        print(op, f'rank {rank}', ' '.join(f'{n}:{int(f[420 * i:420 * (i + 1)].sum())}' for i, n in enumerate(names)), flush=True)


if __name__ == '__main__':
    main()
