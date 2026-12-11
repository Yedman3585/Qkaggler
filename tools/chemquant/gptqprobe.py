"""Round one group's angles by different methods, refit everything else exactly, compare error_2.

    python tools/chemquant/gptqprobe.py VERIFIERS FIT.npz EDGES.npz --cache DIR [--group 0] [--brot 7]
        [--damps 0.01,0.1,1] [--iters 400] [--stages 0.03,0.1,0.25,0.5,1.0] [--only nearest,gptq,staged,sgptq]

All methods start from the same continuous fit; after the group's angles are on the grid, every other angle
and all weights are refit by L-BFGS (float64, exact objective).  Methods:

* nearest:  nearest rounding of the whole group at once;
* gptq:     sequential rounding with error feedback in the group's Gauss-Newton model (weights eliminated),
            damped by damp * mean(diag) (a trust region: undamped, the feedback moves soft angles far
            outside the model's range), act order;
* staged:   freeze the group in stages (top curvature x offset^2, nearest), full refit after each stage;
* sgptq:    the same stages, but each stage's angles are rounded by damped GPTQ (feedback onto the group's
            still-free angles), full refit after each stage.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.linalg as sla

import gnlib as gl

ap = argparse.ArgumentParser()
ap.add_argument('verifiers')
ap.add_argument('fit')
ap.add_argument('edges')
ap.add_argument('--cache', required=True)
ap.add_argument('--group', type=int, default=0)
ap.add_argument('--brot', type=int, default=7)
ap.add_argument('--damps', default='0.01,0.1,1')
ap.add_argument('--iters', type=int, default=400, help='L-BFGS iterations of each stage refit')
ap.add_argument('--final-iters', type=int, default=1500, help='L-BFGS iterations of every final refit')
ap.add_argument('--stages', default='0.03,0.1,0.25,0.5,1.0')
ap.add_argument('--sdamp', type=float, default=0.1, help='damping of sgptq')
ap.add_argument('--only', default='nearest,gptq,staged,sgptq')
a = ap.parse_args()
t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


Tp = gl.load_target(a.verifiers, a.cache)
with np.load(a.fit) as z:
    U = np.asarray(z['U'], np.float64)
    w0 = np.asarray(z['W'], np.float64)
with np.load(a.edges) as z:
    edges = np.asarray(z['tree_edges'], np.int64)
R, B, _ = U.shape
C = w0.shape[2]
theta0 = gl.signed_angles(U.reshape(R * B, gl.N), edges)
prob = gl.Problem(Tp, theta0, w0, edges)
scale = float(1 << (a.brot - 1))
h = 1.0 / scale
g = a.group
rows = slice(g * B, (g + 1) * B)
methods = a.only.split(',')

# gradient check
f0, gth, gw = prob.value_grad(theta0, w0)
rng = np.random.default_rng(0)
dt = rng.standard_normal(theta0.shape) * 1e-7
dw = rng.standard_normal(w0.shape) * 1e-8
fp = prob.value_grad(theta0 + dt, w0 + dw, grad=False)
fm = prob.value_grad(theta0 - dt, w0 - dw, grad=False)
log(f'error_2 {1e3 * np.sqrt(f0):.4f} mHa; grad check fd {(fp - fm) / 2:.6e} analytic '
    f'{np.sum(gth * dt) + np.sum(gw * dw):.6e}')

frozen_g = np.zeros_like(theta0, dtype=bool)
frozen_g[rows] = True
none = np.zeros_like(frozen_g)
_, _, fc = prob.refit(theta0, w0, none, a.final_iters, log, ' (continuous, nothing frozen)')
log(f'continuous baseline after the same refit: {1e3 * np.sqrt(fc):.4f} mHa')


def report(name, th_g):
    th = theta0.copy()
    th[rows] = th_g
    mv = np.abs(th_g - theta0[rows]) / h
    f_fixed = prob.value_grad(th, w0, grad=False)
    _, _, f = prob.refit(th, w0, frozen_g, a.final_iters, log, f' ({name})')
    log(f'RESULT {name}: moves max {mv.max():.2f} steps, >1.5 steps {np.mean(mv > 1.5):.4f}; w fixed '
        f'{gl.MHA2 * (f_fixed - f0):.1f}; refit {1e3 * np.sqrt(f):.4f} mHa, loss over continuous '
        f'{gl.MHA2 * (f - fc):.3f} mHa^2')
    return f


def nearest(x):
    return np.round(x * scale) / scale


if 'nearest' in methods:
    report('nearest', nearest(theta0[rows]))

if 'gptq' in methods:
    Ht, gt, _ = gl.group_model(prob, theta0, w0, g)
    md = float(np.mean(np.diag(Ht)))
    order = np.argsort(-np.diag(Ht))
    log(f'group model built; mean diag {md:.3e}')
    for d in [float(x) for x in a.damps.split(',')]:
        v = gl.gptq(Ht, theta0[rows].ravel(), scale, order, damp=d * md)
        report(f'gptq damp {d:g}', v.reshape(B, gl.NA))
    del Ht


def staged(use_gptq):
    th, w = theta0.copy(), w0.copy()
    frozen = np.zeros_like(frozen_g)
    n = B * gl.NA
    for f in [float(x) for x in a.stages.split(',')]:
        k = int(round(f * n)) - int(frozen[rows].sum())
        if k <= 0:
            continue
        Ht, gt, hd = gl.group_model(prob, th, w, g)
        fr = frozen[rows].ravel()
        x = th[rows].ravel().copy()
        idx = np.flatnonzero(~fr)
        off = x[idx] - nearest(x[idx])
        score = hd[idx] * off ** 2
        pick = idx[np.argsort(-score)[:k]]
        if use_gptq:
            # GPTQ over the free angles: the picked ones first (by score), the rest only receive feedback
            rest = np.setdiff1d(idx, pick)
            sub = np.concatenate([pick, rest])
            Hs = Ht[np.ix_(sub, sub)]
            md = float(np.mean(np.diag(Hs)))
            # feedback is computed in the free sub-model; frozen angles of the group stay where they are
            xs = x[sub].copy()
            Hd = Hs + a.sdamp * md * np.eye(len(sub))
            Hinv = sla.inv(Hd, check_finite=False)
            Uc = sla.cholesky(0.5 * (Hinv + Hinv.T), lower=False, check_finite=False)
            del Hinv
            for q in range(len(pick)):
                v = np.round(xs[q] * scale) / scale
                e = (xs[q] - v) / Uc[q, q]
                xs[q:] -= e * Uc[q, q:]
                xs[q] = v
            x[sub] = xs
        else:
            x[pick] = nearest(x[pick])
        del Ht
        fr[pick] = True
        frozen[rows] = fr.reshape(B, gl.NA)
        th[rows] = x.reshape(B, gl.NA)
        th, w, fval = prob.refit(th, w, frozen, a.iters, log, f' (stage {f:g}, {"sgptq" if use_gptq else "staged"})')
    _, _, ffinal = prob.refit(th, w, frozen_g, a.final_iters, log, ' (final)')
    name = 'sgptq' if use_gptq else 'staged'
    log(f'RESULT {name}: refit {1e3 * np.sqrt(ffinal):.4f} mHa, loss over continuous {gl.MHA2 * (ffinal - fc):.3f} mHa^2')


if 'staged' in methods:
    staged(False)
if 'sgptq' in methods:
    staged(True)
