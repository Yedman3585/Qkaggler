"""Exact continued-fraction model for the frontier's 17 double quadratic nodes.
R(x) = sum_j c_j/(x+X_j) = Om/La, c_j = e_j X_j U(X_j), U = prod_i q_i^2, q_i = x^2+x+gamma_i.
CF: P_k = R_k mod q_{s_k} (linear poly a+bx), (num, den) <- (den, (num - P_k den)/q_{s_k})."""
import numpy as np
from model import EXP, ORDER, mul, inv

GAMMAS = [3169, 3257, 3633, 3854, 3921, 4054, 3519, 3792, 3592, 3431, 3727, 3302, 3977, 3134, 3384, 3671, 3552]
L = 40

def pmul_lin(a, b, D):
    out = mul(a[:, None], D)
    out[:, 1:] ^= mul(b[:, None], D[:, :-1])
    return out

def divq(Nm, g):
    rem = Nm.copy(); Q = np.zeros_like(Nm)
    for i in range(Nm.shape[1] - 1, 1, -1):
        c = rem[:, i].copy()
        Q[:, i - 2] = c; rem[:, i] = 0
        rem[:, i - 1] ^= c; rem[:, i - 2] ^= mul(c, g)
    return Q, rem[:, 0], rem[:, 1]

def qeval(g, xs):
    return mul(xs, xs) ^ xs ^ g

def om_la(K, POS, VAL, gammas=GAMMAS, extra=None):
    S = len(K)
    live = np.arange(35)[None, :] < K[:, None]
    X = np.where(live, EXP[POS % ORDER], 0); E = np.where(live, VAL, 0)
    U = np.ones_like(X)
    for g in gammas:
        qv = qeval(g, X); U = mul(U, mul(qv, qv))
    C = mul(mul(E, X), U)
    if extra is not None: C = mul(C, extra(X))
    La = np.zeros((S, L), np.int64); La[:, 0] = 1
    for j in range(35):
        on = live[:, j]
        sh = np.zeros_like(La); sh[:, 1:] = La[:, :-1]
        new = sh ^ mul(X[:, j][:, None], La)
        La = np.where(on[:, None], new, La)
    Om = np.zeros_like(La)
    for j in range(35):
        on = live[:, j]; rem = La.copy(); Q = np.zeros_like(La)
        for i in range(L - 1, 0, -1):
            c = rem[:, i].copy(); Q[:, i - 1] = c; rem[:, i] = 0; rem[:, i - 1] ^= mul(c, X[:, j])
        Om ^= np.where(on[:, None], mul(C[:, j][:, None], Q), 0)
    return Om, La

def cf(num, den, order, gammas=GAMMAS):
    num = num.copy(); den = den.copy(); S = num.shape[0]
    valid = np.ones(S, bool); P = []; V = []
    for s in order:
        g = gammas[s]
        _, n0, n1 = divq(num, g); _, d0, d1 = divq(den, g)
        nrm = mul(d0, d0) ^ mul(d0, d1) ^ mul(g, mul(d1, d1))
        valid &= nrm != 0; V.append(valid.copy())
        ri = inv(nrm); i0 = mul(d0 ^ d1, ri); i1 = mul(d1, ri)
        a = mul(n0, i0) ^ mul(g, mul(n1, i1)); b = mul(n0, i1) ^ mul(n1, i0) ^ mul(n1, i1)
        P.append((a, b))
        T = num ^ pmul_lin(a, b, den)
        Qt, r0, r1 = divq(T, g)
        assert not (r0[valid] | r1[valid]).any()
        num, den = den, Qt
    return P, V, num, den

def orders():
    n = list(range(17)); out = {}
    out['dbl'] = [i for i in n for _ in (0, 1)]
    out['2full+15x2'] = [0, 0, 1, 1] + n[2:] + n[2:]
    out['17x2'] = n + n
    for k in list(out): out[k + '_rev'] = out[k][::-1]
    return out
