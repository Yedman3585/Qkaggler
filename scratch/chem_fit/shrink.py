"""Shape continuation: from a fitted (R, B0, C) structure prune vectors down to B (and copies to C),
a few at a time, refitting (U, w) by L-BFGS between prunes (f32 GPU).

    python shrink.py IN.npz OUT.npz --B 127 [--C 45] --step 4 --iters 1500 --final 20000 --kappa 1e-5
A vector's importance is the error increase when it is dropped, estimated by the exact
first-order + diagonal second-order change: here simply ||w_rb||^2 * ||phi_rb||-weighted
(both are cheap); the weakest `step` per group go each round.
"""
from __future__ import annotations
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--B', type=int, required=True)
ap.add_argument('--C', type=int, default=None)
ap.add_argument('--step', type=int, default=4)
ap.add_argument('--iters', type=int, default=1500)
ap.add_argument('--final', type=int, default=20000)
ap.add_argument('--kappa', type=float, default=1e-5)
ap.add_argument('--score', default='drop', choices=['drop', 'wnorm'])
a = ap.parse_args()
import jax, jax.numpy as jnp
from fitlib import Problem, make_loss, lbfgs_run

prob = Problem(jnp.float32)
z = np.load(a.inp); U, W = z['U'].astype(np.float64), z['W'].astype(np.float64)
f = make_loss(prob, a.kappa)
t0 = time.time()


def fit(U, W, iters):
    p = (jnp.asarray(U, jnp.float32), jnp.asarray(W, jnp.float32))
    p = lbfgs_run(f, p, iters, chunk=min(500, iters))
    return np.asarray(p[0], np.float64), np.asarray(p[1], np.float64)


def drop_scores(U, W):
    """Exact error_2^2 increase if vector (r,b) is removed (others fixed), via low-rank update."""
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    Ph = u[:, :, prob.i64] * u[:, :, prob.j64] * prob.sm64
    A = np.einsum('rbc,rbp->rcp', W, Ph)
    Af = A.reshape(-1, A.shape[-1])
    H = Af.T @ Af - prob.Tw64
    # removing b: A_r -> A_r - w_b phi_b^T;  dG = -(g ph^T + ph g^T) + s ph ph^T,  g = A_r^T w_b, s = |w_b|^2
    # dE = 2<H, dG> + |dG|^2, all through inner products (no P x P temporaries per vector)
    G = np.einsum('rbc,rcp->rbp', W, A)
    HPh = np.einsum('pq,rbq->rbp', H, Ph)
    s = np.sum(W ** 2, axis=2)
    gHb = np.sum(G * HPh, axis=2); bHb = np.sum(Ph * HPh, axis=2)
    aa = np.sum(G * G, axis=2); bb = np.sum(Ph * Ph, axis=2); ab = np.sum(G * Ph, axis=2)
    inner = -2 * gHb + s * bHb
    dd = 2 * (aa * bb + ab ** 2) - 4 * s * ab * bb + s ** 2 * bb ** 2
    return 2 * inner + dd


def wnorm_scores(U, W):
    return np.sum(W ** 2, axis=2)


R, B0, C0 = W.shape
print('start', prob.exact(U, W), 'shape', W.shape, flush=True)
while U.shape[1] > a.B or (a.C and W.shape[2] > a.C):
    if U.shape[1] > a.B:
        k = min(a.step, U.shape[1] - a.B)
        sc = drop_scores(U, W) if a.score == 'drop' else wnorm_scores(U, W)
        keep = np.argsort(sc, axis=1)[:, k:]
        keep.sort(axis=1)
        U = np.take_along_axis(U, keep[:, :, None], axis=1)
        W = np.take_along_axis(W, keep[:, :, None], axis=1)
    if a.C and W.shape[2] > a.C:
        k = min(a.step, W.shape[2] - a.C)
        cn = np.sum(W ** 2, axis=1)                 # (R, C) proxy
        keepc = np.argsort(cn, axis=1)[:, k:]; keepc.sort(axis=1)
        W = np.take_along_axis(W, keepc[:, None, :], axis=2)
    e0 = prob.exact(U, W)[0]
    U, W = fit(U, W, a.iters)
    e, D = prob.exact(U, W)
    print(f'shape {W.shape}  after prune {1e3*e0:.3f}  after refit {1e3*e:.3f} mHa  D={D:.2f}  t={time.time()-t0:.0f}s', flush=True)
    np.savez(a.out, U=U, W=W, err=e, D=D)
if a.final:
    U, W = fit(U, W, a.final)
    e, D = prob.exact(U, W)
    print(f'final {W.shape} {1e3*e:.3f} mHa D={D:.2f} t={time.time()-t0:.0f}s', flush=True)
    np.savez(a.out, U=U, W=W, err=e, D=D)
