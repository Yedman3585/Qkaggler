"""float64 numpy/OpenBLAS fitter: Gram-form error_2 with a hand-written gradient + scipy L-BFGS.

    python npfit.py IN.npz OUT.npz --iters 20000 --kappa 1e-5 [--L 1100] [--threads 12]
"""
from __future__ import annotations
import argparse, os, time
ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--iters', type=int, default=20000)
ap.add_argument('--kappa', type=float, default=1e-5)
ap.add_argument('--L', type=int, default=1100)
ap.add_argument('--threads', type=int, default=12)
ap.add_argument('--report', type=int, default=250)
ap.add_argument('--maxcor', type=int, default=30)
ap.add_argument('--check', action='store_true')
ap.add_argument('--check-part', default='all')
a = ap.parse_args()
os.environ.setdefault('OPENBLAS_NUM_THREADS', str(a.threads))
import numpy as np
from scipy.optimize import minimize
from target import load

z = load()
Tw = z['Tw']; ii = z['i']; jj = z['j']; sm = z['sm']
lam, V = np.linalg.eigh(Tw)
o = np.argsort(np.abs(lam))[::-1][:a.L]
lamL, VL = lam[o].copy(), np.ascontiguousarray(V[:, o])
T2 = float(np.sum(Tw ** 2))
N = 76; P = len(ii)
zz = np.load(a.inp)
U0, W0 = np.asarray(zz['U'], np.float64), np.asarray(zz['W'], np.float64)
R, B, C = W0.shape
nU = U0.size


def fg(x, need_grad=True):
    U = x[:nU].reshape(R, B, N); W = x[nU:].reshape(R, B, C)
    nrm = np.linalg.norm(U, axis=2, keepdims=True)
    u = U / nrm
    Ph = u[:, :, ii] * u[:, :, jj] * sm                     # (R,B,P)
    A = np.einsum('rbc,rbp->rcp', W, Ph, optimize=True).reshape(R * C, P)
    G = A @ A.T
    AV = A @ VL
    e2 = float(np.sum(G * G) - 2 * np.sum(lamL * np.sum(AV * AV, axis=0)) + T2)
    s1 = np.sum(np.abs(W), axis=1); s0 = np.sum(W, axis=1)
    D = 0.5 * float(np.sum(s1 ** 2 - s0 ** 2))
    f = 1e4 * (e2 + a.kappa * D)
    if not need_grad:
        return f, e2, D
    E = 4 * (G @ A - (AV * lamL) @ VL.T)                     # dL/dA  (RC, P)
    E = E.reshape(R, C, P)
    gW = np.einsum('rcp,rbp->rbc', E, Ph, optimize=True)
    gW += a.kappa * (s1[:, None, :] * np.sign(W) - s0[:, None, :])
    Psi = np.einsum('rbc,rcp->rbp', W, E, optimize=True) * sm  # dL/dphi * s
    M = np.zeros((R, B, N, N))
    M[:, :, ii, jj] = Psi
    M = M + np.swapaxes(M, 2, 3)
    du = np.einsum('rbnm,rbm->rbn', M, u, optimize=True)
    gU = (du - u * np.sum(u * du, axis=2, keepdims=True)) / nrm
    g = 1e4 * np.concatenate([gU.ravel(), gW.ravel()])
    return f, g


x0 = np.concatenate([U0.ravel(), W0.ravel()])
if a.check:
    f0, g0 = fg(x0)
    rng = np.random.default_rng(0)
    d = rng.normal(size=x0.size)
    if a.check_part == "U": d[nU:] = 0
    if a.check_part == "W": d[:nU] = 0
    for h in (1e-5, 1e-6, 1e-7):
        fd = (fg(x0 + h * d, False)[0] - fg(x0 - h * d, False)[0]) / (2 * h)
        print('fd', fd, 'analytic', g0 @ d)
    t = time.time()
    for _ in range(5):
        fg(x0)
    print('sec per f+g', (time.time() - t) / 5)
    raise SystemExit
t0 = time.time(); cnt = [0]; best = [np.inf]


def cb(xk):
    cnt[0] += 1
    if cnt[0] % a.report == 0:
        f, e2, D = fg(xk, False)
        e = np.sqrt(max(e2, 0))
        print(f'{cnt[0]:7d} it t={time.time()-t0:7.0f}s error_2={1e3*e:.4f} mHa D={D:.2f}', flush=True)
        if e < best[0]:
            best[0] = e
            np.savez(a.out, U=xk[:nU].reshape(R, B, N), W=xk[nU:].reshape(R, B, C), err=e, D=D)


f, e2, D = fg(x0, False)
print('start error_2', 1e3 * np.sqrt(e2), 'D', D, flush=True)
res = minimize(fg, x0, jac=True, method='L-BFGS-B', callback=cb,
               options={'maxiter': a.iters, 'maxcor': a.maxcor, 'ftol': 0, 'gtol': 0, 'maxfun': a.iters * 3})
f, e2, D = fg(res.x, False)
print('final error_2', 1e3 * np.sqrt(e2), 'D', D, res.message, flush=True)
if np.sqrt(e2) < best[0]:
    np.savez(a.out, U=res.x[:nU].reshape(R, B, N), W=res.x[nU:].reshape(R, B, C), err=np.sqrt(e2), D=D)
