"""Exact error_2 objective (numpy, float64) and the Gauss-Newton form of one group, for quantizer probes.

The packed, multiplicity-weighted residual D = X^T X - T' (2926 x 2926) has ||D||_F = error_2 (Ha).
Angles are theta/pi (the verifier's units), rows in the order of the two-body table (group-major).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla

N = 76
NA = N - 1
IL = np.tril_indices(N)
MULT = np.where(IL[0] == IL[1], 1.0, 2.0)
SQ = np.sqrt(MULT)
NP = len(MULT)
MHA2 = 1e6


def load_target(verifiers: str, cache: str | None = None) -> np.ndarray:
    path = Path(cache) / 'target_packed.npy' if cache else None
    if path is not None and path.exists():
        return np.load(path)
    sys.path.insert(0, verifiers)
    from dfthcsos.scoreinfra.reference import check_fcidump, load_fixed_shifts, load_reference
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
    ref = load_reference(check_fcidump())
    tei = np.asarray(ref['tei'], np.float64)
    S = np.asarray(symmetric_from_lower(load_fixed_shifts()['Hsym_lower'], N), np.float64)
    tp = tei[IL[0], IL[1]][:, IL[0], IL[1]]
    del tei
    svec, dvec = S[IL], (IL[0] == IL[1]).astype(np.float64)
    Tp = (tp + 0.5 * (np.outer(svec, dvec) + np.outer(dvec, svec))) * np.outer(SQ, SQ)
    if path is not None:
        np.save(path, Tp)
    return Tp


def pk(M):
    return M[..., IL[0], IL[1]] * SQ


def unpk_many(V):
    """(k, NP) dual vectors -> (k, N, N) symmetric Y with <T, Y>_F = pk(T).v."""
    Y = np.zeros((V.shape[0], N, N))
    Y[:, IL[0], IL[1]] = V / SQ
    Y += np.transpose(Y, (0, 2, 1))
    d = np.arange(N)
    Y[:, d, d] *= 0.5
    return Y


def signed_angles(vectors, edges):
    v = np.array(vectors, dtype=np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    theta = np.zeros((len(v), len(edges)))
    for t in range(len(edges) - 1, -1, -1):
        p, q = edges[t]
        s = np.where(v[:, p] > 0, 1.0, np.where(v[:, p] < 0, -1.0, np.where(v[:, q] > 0, -1.0, 1.0)))
        theta[:, t] = np.arctan2(s * v[:, q], s * v[:, p])
        v[:, p] = s * np.hypot(v[:, p], v[:, q])
        v[:, q] = 0.0
    return theta / np.pi


def decode(theta, edges, tangents=False):
    """The verifier's Givens tree: rows of theta/pi -> unit vectors (nv, N), and with tangents
    d u / d theta as (nv, NA, N)."""
    nv, na = theta.shape
    u = np.zeros((N, nv))
    u[0] = 1.0
    du = np.zeros((N, nv, na)) if tangents else None
    c_all, s_all = np.cos(np.pi * theta).T.copy(), np.sin(np.pi * theta).T.copy()
    for t, (p, q) in enumerate(edges):
        c, s = c_all[t], s_all[t]
        up, uq = u[p].copy(), u[q]
        u[p] = c * up - s * uq
        u[q] = s * up + c * uq
        if tangents:
            dp = du[p].copy()
            dq = du[q]
            du[p] = c[:, None] * dp - s[:, None] * dq
            du[q] = s[:, None] * dp + c[:, None] * dq
            du[p][:, t] = -np.pi * u[q]
            du[q][:, t] = np.pi * u[p]
    return u.T.copy(), (np.transpose(du, (1, 2, 0)) if tangents else None)


def packed_outer(u):
    """pk(u u^T) for rows of u: (nv, NP)."""
    return u[:, IL[0]] * u[:, IL[1]] * SQ


class Problem:
    def __init__(self, Tp, theta, w, edges):
        self.Tp, self.edges = Tp, edges
        self.R, self.B, self.C = w.shape
        self.theta0 = np.array(theta, np.float64)      # (R*B, NA)
        self.w0 = np.array(w, np.float64)
        self.TT = float(np.sum(Tp * Tp))

    def value_grad(self, theta, w, grad=True):
        R, B, C = self.R, self.B, self.C
        u, du = decode(theta, self.edges, tangents=grad)
        P = packed_outer(u).reshape(R, B, NP)
        X = np.matmul(np.transpose(w, (0, 2, 1)), P).reshape(R * C, NP)
        XT = X @ self.Tp
        Gm = X @ X.T
        f = float(np.sum(Gm * Gm) - 2.0 * np.sum(X * XT) + self.TT)
        if not grad:
            return f
        Yp = (Gm @ X - XT).reshape(R, C, NP)             # X D with D = X^T X - T
        gw = 4.0 * np.matmul(P, np.transpose(Yp, (0, 2, 1)))
        Ym = unpk_many(Yp.reshape(R * C, NP)).reshape(R, C, N, N)
        ur = u.reshape(R, B, N)
        YU = np.matmul(Ym, np.transpose(ur, (0, 2, 1))[:, None])   # (R, C, N, B): Y_c u_b
        gu = 8.0 * np.einsum('rbc,rcpb->rbp', w, YU, optimize=True).reshape(R * B, N)
        gth = np.einsum('vin,vn->vi', du, gu, optimize=True)
        return f, gth, gw

    def refit(self, theta, w, frozen, iters=500, log=None, tag=''):
        """L-BFGS on the free angles (frozen: bool (R*B, NA)) and all weights; returns theta, w, f."""
        from scipy.optimize import minimize
        free = ~frozen
        nf = int(free.sum())
        th = theta.copy()
        shape_w = w.shape
        t0 = time.time()
        calls = [0]

        def fun(x):
            th[free] = x[:nf]
            f, gth, gw = self.value_grad(th, x[nf:].reshape(shape_w))
            calls[0] += 1
            return f, np.concatenate([gth[free], gw.ravel()])

        x0 = np.concatenate([theta[free], w.ravel()])
        res = minimize(fun, x0, jac=True, method='L-BFGS-B',
                       options={'maxiter': iters, 'maxfun': 2 * iters, 'maxcor': 30, 'gtol': 1e-16, 'ftol': 1e-18})
        th[free] = res.x[:nf]
        w2 = res.x[nf:].reshape(shape_w)
        if log:
            log(f'  refit{tag}: {res.nit} it, {calls[0]} calls, {time.time() - t0:.0f}s, '
                f'error_2 {1e3 * np.sqrt(res.fun):.4f} mHa')
        return th, w2, float(res.fun)


def group_model(prob: Problem, theta, w, g, ridge=1e-12):
    """GN form of error^2 in group g's angles with g's weights eliminated: (Ht, gt, Hdiag_theta).

    error^2(theta_g + p) ~ E + gt.p + p^T Ht p, other groups fixed, g's weights refit."""
    R, B, C = prob.R, prob.B, prob.C
    rows = slice(g * B, (g + 1) * B)
    u_all, _ = decode(theta, prob.edges)
    P_all = packed_outer(u_all).reshape(R, B, NP)
    X_all = np.einsum('rbc,rbk->rck', w, P_all)
    ug, Tn = decode(theta[rows], prob.edges, tangents=True)
    wg = w[g]
    Xm = np.einsum('bc,bp,bq->cpq', wg, ug, ug)
    G = np.einsum('cpq,dpq->cd', Xm, Xm)
    UU = ug @ ug.T
    TU = np.einsum('bin,cn->bic', Tn, ug)
    FP = np.einsum('bp,cpq,bq->bc', ug, Xm, ug)
    XU = np.einsum('cpq,bq->bcp', Xm, ug)
    FT = 2.0 * np.einsum('bin,bcn->bic', Tn, XU)
    WG = wg @ G @ wg.T
    A = np.einsum('bic,dc->bid', FT, wg)
    n = B * NA
    Tflat = Tn.reshape(n, N)
    Hth = np.empty((n, n))
    for b in range(B):
        r_ = slice(b * NA, (b + 1) * NA)
        tt = (Tn[b] @ Tflat.T).reshape(NA, B, NA)
        K = 2.0 * (tt * UU[b][None, :, None] + TU[b][:, :, None] * TU[:, :, b][None, :, :])
        Hth[r_] = (2.0 * K * WG[b][None, :, None] + 2.0 * A[b][:, :, None] * A[:, :, b][None, :, :]).reshape(NA, n)
    Hth = 0.5 * (Hth + Hth.T)
    Gw = wg @ G
    WFP = wg @ FP.T
    Htw = np.empty((n, B * C))
    for b in range(B):                                   # row blocks: no (B, NA, B, C) temporaries
        Htw[b * NA:(b + 1) * NA] = (4.0 * TU[b][:, :, None] * (UU[b][:, None] * Gw[b][None, :])[None]
                                    + 2.0 * FT[b][:, None, :] * WFP[b][None, :, None]).reshape(NA, B * C)
    Hww = (2.0 * (UU ** 2)[:, None, :, None] * G[None, :, None, :]
           + 2.0 * FP[:, None, None, :] * FP.T[None, :, :, None]).reshape(B * C, B * C)
    Hww = 0.5 * (Hww + Hww.T)
    Xflat = X_all.reshape(R * C, NP)
    D = Xflat.T @ Xflat
    D -= prob.Tp
    Yp = X_all[g] @ D
    del D
    Ym = unpk_many(Yp)
    YU = np.einsum('cpq,bq->bcp', Ym, ug)
    gth = (4.0 * np.einsum('bc,bin,bcn->bi', wg, 2.0 * Tn, YU)).reshape(n)
    gw = (4.0 * np.einsum('bp,bcp->bc', ug, YU)).reshape(B * C)
    # eliminate the weights (ridge covers the copy-mixing null space, which does not couple to theta)
    lam = ridge * np.trace(Hww) / Hww.shape[0]
    cf = sla.cho_factor(Hww + lam * np.eye(Hww.shape[0]), lower=True)
    M = sla.cho_solve(cf, Htw.T)                      # Hww^-1 Hwt  (BC, n)
    del cf, Hww
    hd = np.diag(Hth).copy()
    gt = gth - M.T @ gw
    step = 1024
    for i in range(0, n, step):                         # Ht = Hth - Htw Hww^-1 Hwt, in place, by row blocks
        Hth[i:i + step] -= Htw[i:i + step] @ M
    del M, Htw
    Hth += Hth.T                                        # symmetrize in place (both halves now hold the sum)
    Hth *= 0.5
    return Hth, gt, hd


def gptq(Ht, x0, scale, order, damp=0.0, lin=None):
    """Sequential rounding (Babai's nearest plane) of x0 on the grid 1/scale in the given order, with exact error
    feedback in the model (Ht + damp I).  lin (optional) is the model's linear term: the start is shifted to the
    damped model's own optimum.  Returns the rounded vector (in the original order)."""
    n = len(x0)
    H = Ht[np.ix_(order, order)].copy()
    H[np.diag_indices(n)] += damp
    x = x0[order].copy()
    if lin is not None:
        x -= 0.5 * sla.solve(H, lin[order], assume_a='pos')
    Hinv = sla.inv(H, check_finite=False)
    Uc = sla.cholesky(0.5 * (Hinv + Hinv.T), lower=False, check_finite=False)
    del Hinv
    for q in range(n):
        v = np.round(x[q] * scale) / scale
        e = (x[q] - v) / Uc[q, q]
        x[q:] -= e * Uc[q, q:]
        x[q] = v
    out = np.empty(n)
    out[order] = x
    return out
