"""Rounding loss of one group in the Gauss-Newton model: how much can a better quantizer gain?

    python tools/chemquant/hessprobe.py VERIFIERS FIT.npz EDGES.npz [--group 0] [--brot 7] [--cache DIR]

FIT.npz is a continuous factorization (U, W); EDGES.npz holds the public `tree_edges`.  For one
group g the script builds the exact Gauss-Newton form of error_2^2 in that group's angles (theta/pi,
the verifier's units) and weights w:

    error_2^2(theta + p, w + q) ~ error_2^2 + g.(p, q) + (p, q)^T H (p, q),

eliminates the weights (they stay continuous and are refit), and compares in that model, with the
other groups fixed:

* nearest rounding (w fixed / w refit), checked against the exact nonlinear error;
* a staged schedule like quantize.py (freeze the top curvature x offset^2 angles, refit the rest);
* GPTQ (sequential rounding in act order with exact error feedback, Babai's nearest plane);
* +-1 coordinate descent after either.

All losses are increases of error_2^2 in mHa^2 (the full staged run on all 9 groups adds about
274 mHa^2: 13.67 -> 21.39 mHa).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla

ap = argparse.ArgumentParser()
ap.add_argument('verifiers')
ap.add_argument('fit')
ap.add_argument('edges')
ap.add_argument('--group', type=int, default=0)
ap.add_argument('--brot', type=int, default=7)
ap.add_argument('--cache', default=None, help='directory for the packed target (saves the FCIDUMP parse)')
ap.add_argument('--sweeps', type=int, default=30, help='max +-1 descent sweeps in the model')
ap.add_argument('--floor', type=float, default=1e-6, help='eigenvalue floor (relative) for the continuous step p*')
a = ap.parse_args()
sys.path.insert(0, a.verifiers)
from dfthcsos.scoreinfra.reference import check_fcidump, load_fixed_shifts, load_reference  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, symmetric_from_lower  # noqa: E402

t0 = time.time()
MHA2 = 1e6
N = 76
il = np.tril_indices(N)
mult = np.where(il[0] == il[1], 1.0, 2.0)
sq = np.sqrt(mult)
NP = len(mult)


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


# ---- target: packed, multiplicity-weighted T' = tei + (S x I + I x S) / 2 ------------------------
cache = Path(a.cache) / 'target_packed.npy' if a.cache else None
if cache is not None and cache.exists():
    Tp = np.load(cache)
else:
    ref = load_reference(check_fcidump())
    tei = np.asarray(ref['tei'], np.float64)
    S = np.asarray(symmetric_from_lower(load_fixed_shifts()['Hsym_lower'], N), np.float64)
    tp = tei[il[0], il[1]][:, il[0], il[1]]
    del tei
    svec, dvec = S[il], (il[0] == il[1]).astype(np.float64)
    Tp = (tp + 0.5 * (np.outer(svec, dvec) + np.outer(dvec, svec))) * np.outer(sq, sq)
    del tp
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, Tp)
log('target ready')


def pk(M):
    """Packed, weighted form of symmetric matrices (..., N, N) -> (..., NP); <A, B>_F = pk(A).pk(B)."""
    return M[..., il[0], il[1]] * sq


def unpk(v):
    """Inverse of pk for a vector of the dual space: Y with <T, Y>_F = pk(T).v."""
    Y = np.zeros((N, N))
    Y[il[0], il[1]] = v / sq
    return Y + Y.T - np.diag(np.diag(Y))


def signed_angles(vectors, edges):
    """encode.signed_angles: theta/pi in [-1/2, 1/2) reproducing each row up to a global sign."""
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


def decode_tangents(theta, edges):
    """The verifier's Givens tree and d u / d theta (theta in units of pi): (nv, N), (nv, N-1, N)."""
    nv, na = theta.shape
    u = np.zeros((nv, N))
    u[:, 0] = 1.0
    du = np.zeros((nv, na, N))
    for t, (p, q) in enumerate(edges):
        c, s = np.cos(np.pi * theta[:, t]), np.sin(np.pi * theta[:, t])
        up, uq = u[:, p].copy(), u[:, q].copy()
        u[:, p], u[:, q] = c * up - s * uq, s * up + c * uq
        dp, dq = du[:, :, p].copy(), du[:, :, q].copy()
        du[:, :, p], du[:, :, q] = c[:, None] * dp - s[:, None] * dq, s[:, None] * dp + c[:, None] * dq
        du[:, t, p], du[:, t, q] = -np.pi * u[:, q], np.pi * u[:, p]
    return u, du


# ---- factorization ------------------------------------------------------------------------------
with np.load(a.fit) as z:
    U = np.asarray(z['U'], np.float64)
    w = np.asarray(z['W'], np.float64)
with np.load(a.edges) as z:
    edges = np.asarray(z['tree_edges'], np.int64)
R, B, _ = U.shape
C = w.shape[2]
NA = N - 1
U /= np.linalg.norm(U, axis=2, keepdims=True)
g = a.group
scale = float(1 << (a.brot - 1))
h = 1.0 / scale


def packed_X(Ug, wg):
    P = pk(np.einsum('bp,bq->bpq', Ug, Ug))           # (B, NP)
    return wg.T @ P                                    # (C, NP)


Xall = np.concatenate([packed_X(U[r], w[r]) for r in range(R)])   # (R*C, NP)
Xother = np.delete(Xall, np.s_[g * C:(g + 1) * C], axis=0)
Dother = Xother.T @ Xother - Tp                       # residual without group g


def err2(Xg):
    D = Dother + Xg.T @ Xg
    return float(np.sum(D * D))


theta = signed_angles(U[g], edges)
ug, Tn = decode_tangents(theta, edges)
assert np.max(np.abs(np.abs(np.sum(ug * U[g], axis=1)) - 1)) < 1e-9
wg = w[g]
Xg = packed_X(ug, wg)
E0 = err2(Xg)
log(f'error_2 {1e3 * np.sqrt(E0):.4f} mHa (group {g} of {R}x{B}x{C})')

# finite-difference check of the tangents
rng = np.random.default_rng(1)
dth = rng.standard_normal(theta.shape) * 1e-6
u2, _ = decode_tangents(theta + dth, edges)
fd = u2 - ug
an = np.einsum('bin,bi->bn', Tn, dth)
log(f'tangent check: max |fd - analytic| {np.max(np.abs(fd - an)):.2e} (step 1e-6)')

# ---- Gauss-Newton blocks ------------------------------------------------------------------------
Xm = np.einsum('bc,bp,bq->cpq', wg, ug, ug)           # (C, N, N)
G = np.einsum('cpq,dpq->cd', Xm, Xm)
UU = ug @ ug.T
TU = np.einsum('bin,cn->bic', Tn, ug)                # TU[b,i,b'] = t_bi . u_b'
FP = np.einsum('bp,cpq,bq->bc', ug, Xm, ug)           # <P_b, X_c>
XU = np.einsum('cpq,bq->bcp', Xm, ug)                 # X_c u_b
FT = 2.0 * np.einsum('bin,bcn->bic', Tn, XU)          # <T_bi, X_c>
WG = wg @ G @ wg.T
A = np.einsum('bic,dc->bid', FT, wg)                  # A[b,i,b'] = w_b' . F_T[b,i]
n = B * NA
Tflat = Tn.reshape(n, N)

Hth = np.empty((n, n))
for b in range(B):
    rows = slice(b * NA, (b + 1) * NA)
    tt = (Tn[b] @ Tflat.T).reshape(NA, B, NA)
    K = 2.0 * (tt * UU[b][None, :, None] + TU[b][:, :, None] * TU[:, :, b][None, :, :])
    Hth[rows] = (2.0 * K * WG[b][None, :, None] + 2.0 * A[b][:, :, None] * A[:, :, b][None, :, :]).reshape(NA, n)
Hth = 0.5 * (Hth + Hth.T)
Gw = wg @ G                                            # (G w_b)_c
WFP = wg @ FP.T                                        # w_b . F_P[b']
Htw = (4.0 * TU[:, :, :, None] * UU[:, None, :, None] * Gw[:, None, None, :]
       + 2.0 * FT[:, :, None, :] * WFP[:, None, :, None]).reshape(n, B * C)
Hww = (2.0 * (UU ** 2)[:, None, :, None] * G[None, :, None, :]
       + 2.0 * FP[:, None, None, :] * FP.T[None, :, :, None]).reshape(B * C, B * C)
Hww = 0.5 * (Hww + Hww.T)

# linear term: d error^2 = 4 sum_c <dX_c, Y_c>, Y_c = D X_c (packed dual)
Dfull = Dother + Xg.T @ Xg
Yp = Xg @ Dfull                                        # (C, NP), D symmetric
del Dfull
Ym = np.stack([unpk(Yp[c]) for c in range(C)])
YU = np.einsum('cpq,bq->bcp', Ym, ug)                  # Y_c u_b
gth = (4.0 * np.einsum('bc,bin,bcn->bi', wg, 2.0 * Tn, YU)).reshape(n)
gw = (4.0 * np.einsum('bp,bcp->bc', ug, YU)).reshape(B * C)
log(f'blocks built: |g_theta| {np.linalg.norm(gth):.3e}  |g_w| {np.linalg.norm(gw):.3e}')

# model check against the exact error for a small random perturbation
pt = rng.standard_normal(n) * 2e-4
pw = rng.standard_normal(B * C) * 2e-5
u2, _ = decode_tangents(theta + pt.reshape(B, NA), edges)
exact = err2(packed_X(u2, wg + pw.reshape(B, C))) - E0
model = gth @ pt + gw @ pw + pt @ Hth @ pt + 2 * pt @ Htw @ pw + pw @ Hww @ pw
log(f'model check (small step): exact {MHA2 * exact:.6f}  model {MHA2 * model:.6f} mHa^2')

# ---- eliminate the weights ----------------------------------------------------------------------
ev, V = np.linalg.eigh(Hww)
keep = ev > ev.max() * 1e-12
log(f'H_ww: {B * C} dims, {np.sum(~keep)} null (copy-mixing gauge is {C * (C - 1) // 2})')
Vk, ek = V[:, keep], ev[keep]
M1 = Htw @ Vk                                          # (n, k)
Ht = Hth - (M1 / ek) @ M1.T
Ht = 0.5 * (Ht + Ht.T)
gt = gth - (M1 / ek) @ (Vk.T @ gw)
c0 = -0.25 * np.sum((Vk.T @ gw) ** 2 / ek)
del M1, Hth
log(f'reduced model: refit-w gain at the start {MHA2 * c0:.4f} mHa^2')

et, Vt = np.linalg.eigh(Ht)
log(f'H~ eigenvalues: min {et[0]:.3e} max {et[-1]:.3e}; trace {np.sum(et):.3e}; '
    f'median {np.median(et):.3e}')
pstar = -0.5 * (Vt @ ((Vt.T @ gt) / np.maximum(et, et[-1] * a.floor)))
Lstar = c0 - 0.25 * float(gt @ (-2.0 * pstar))
log(f'continuous optimum in the model: {MHA2 * Lstar:.4f} mHa^2 (|p*| max {np.max(np.abs(pstar)):.2e})')
that = theta.reshape(n) + pstar


def Lmodel(v):
    d = v - that
    return Lstar + float(d @ Ht @ d)


def exact_wrefit(vwords, iters=300):
    """Exact error^2 increase with group g's angles at vwords and its weights refit (L-BFGS)."""
    from scipy.optimize import minimize
    u2, _ = decode_tangents(vwords.reshape(B, NA), edges)
    P = pk(np.einsum('bp,bq->bpq', u2, u2))

    def fg(x):
        W2 = x.reshape(B, C)
        X2 = W2.T @ P
        D = Dother + X2.T @ X2
        f = float(np.sum(D * D))
        gX = 4.0 * (X2 @ D)                             # (C, NP)
        return f, (P @ gX.T).ravel()

    f_fixed = fg(wg.ravel())[0]
    res = minimize(fg, wg.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': iters, 'maxcor': 30, 'gtol': 1e-16, 'ftol': 1e-18})
    return f_fixed - E0, res.fun - E0


qnear = np.round(theta.reshape(n) * scale) / scale
d0 = qnear - theta.reshape(n)
log(f'offsets: mean offset^2 / step^2 {np.mean(d0 ** 2) / h ** 2:.4f} (uniform 1/12 = 0.0833); '
    f'curvature-weighted {np.sum(np.diag(Ht) * d0 ** 2) / np.sum(np.diag(Ht)) / h ** 2:.4f}')
log(f'expected loss, uniform offsets: nearest (w refit) {MHA2 * h * h / 12 * np.sum(et):.2f} mHa^2')
log(f'nearest rounding, model (w refit): {MHA2 * Lmodel(qnear):.3f} mHa^2')
ef, er = exact_wrefit(qnear)
log(f'nearest rounding, exact: w fixed {MHA2 * ef:.3f}  w refit {MHA2 * er:.3f} mHa^2')


def gptq(order):
    Hp = Ht[np.ix_(order, order)]
    Hinv = np.linalg.inv(Hp)
    Uc = sla.cholesky(0.5 * (Hinv + Hinv.T), lower=False)
    x = that[order].copy()
    tot = 0.0
    for q in range(n):
        v = np.round(x[q] * scale) / scale
        e = (x[q] - v) / Uc[q, q]
        tot += e * e
        x[q:] -= e * Uc[q, q:]
        x[q] = v
    out = np.empty(n)
    out[order] = x
    piv = 1.0 / np.diag(Uc) ** 2
    return out, tot, piv


def descend(v, sweeps):
    """+-1 step coordinate descent on the model, exact; returns the new words and the accepted count."""
    v = v.copy()
    r = Ht @ (v - that)
    dg = np.diag(Ht)
    moves = 0
    for _ in range(sweeps):
        acc = 0
        for q in np.argsort(-dg):
            for s in (h, -h):
                dl = 2 * s * r[q] + s * s * dg[q]
                if dl < -1e-18:
                    v[q] += s
                    r += s * Ht[q]
                    acc += 1
                    break
        moves += acc
        if acc == 0:
            break
    return v, moves


def staged(fracs, smart=True):
    frozen = np.zeros(n, dtype=bool)
    v = that.copy()
    for f in fracs:
        free = ~frozen
        # conditional optimum of the free angles given the frozen ones
        if frozen.any():
            Hff = Ht[np.ix_(free, free)]
            rhs = Ht[np.ix_(free, frozen)] @ (v[frozen] - that[frozen])
            v[free] = that[free] - sla.solve(Hff, rhs, assume_a='pos')
        k = int(round(f * n)) - int(frozen.sum())
        if k <= 0:
            continue
        idx = np.flatnonzero(free)
        off = v[idx] - np.round(v[idx] * scale) / scale
        score = np.diag(Ht)[idx] * off ** 2 if smart else np.diag(Ht)[idx]
        pick = idx[np.argsort(-score)[:k]]
        v[pick] = np.round(v[pick] * scale) / scale
        frozen[pick] = True
    return v


FR = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.0]
vs = staged(FR)
log(f'staged (12 stages, curvature x offset^2): model {MHA2 * Lmodel(vs):.3f} mHa^2')
vs2, mv = descend(vs, a.sweeps)
log(f'  + descent ({mv} moves): model {MHA2 * Lmodel(vs2):.3f}')

order = np.argsort(-np.diag(Ht))
vg, tot, piv = gptq(order)
log(f'GPTQ act order: model {MHA2 * Lmodel(vg):.3f} mHa^2 (sum err^2 + L* {MHA2 * (tot + Lstar):.3f}); '
    f'expected with uniform offsets {MHA2 * h * h / 12 * np.sum(piv):.3f}')
vg2, mv = descend(vg, a.sweeps)
log(f'  + descent ({mv} moves): model {MHA2 * Lmodel(vg2):.3f}')
logdet = np.sum(np.log(et))
log(f'geometric bound n det^(1/n) h^2/12: {MHA2 * h * h / 12 * n * np.exp(logdet / n):.3f} mHa^2')

for name, v in (('staged+descent', vs2), ('GPTQ', vg), ('GPTQ+descent', vg2)):
    ef, er = exact_wrefit(v)
    log(f'{name}: exact w fixed {MHA2 * ef:.3f}  w refit {MHA2 * er:.3f} mHa^2  (model {MHA2 * Lmodel(v):.3f})')
