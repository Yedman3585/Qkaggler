"""Prune & regrow basin moves for a fitted (R,B,C) structure.

Each cycle: drop the k weakest vectors of each group (exact drop score), add k new vectors per group chosen
to maximize the first-order gain  sum_c (u^T Y_rc u)^2,  Y_rc = unpack(H a_rc)  (H = A^T A - T after the drop),
with their weights by exact line search along the gradient direction, then refit (U, w) by f32 L-BFGS on the GPU.
A cycle is kept only if the refit error beats the best so far.

    python regrow.py IN.npz OUT.npz --cycles 30 --k 3 --iters 2000 --kappa 1e-5
"""
from __future__ import annotations
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--cycles', type=int, default=30)
ap.add_argument('--k', type=int, default=3)
ap.add_argument('--iters', type=int, default=2000)
ap.add_argument('--kappa', type=float, default=1e-5)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
import jax, jax.numpy as jnp
from fitlib import Problem, make_loss, lbfgs_run

prob = Problem(jnp.float32)
i64, j64, sm64, T64 = prob.i64, prob.j64, prob.sm64, prob.Tw64
N = 76
rng = np.random.default_rng(a.seed)
f = make_loss(prob, a.kappa)


def phi_of(u):
    return u[..., i64] * u[..., j64] * sm64


def unpack(v):
    X = np.zeros((N, N)); X[i64, j64] = v / sm64; X[j64, i64] = v / sm64
    return X


def state(U, W):
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    Ph = phi_of(u)
    A = np.einsum('rbc,rbp->rcp', W, Ph)
    Af = A.reshape(-1, A.shape[-1])
    return u, Ph, A, Af.T @ Af - T64


def drop_scores(W, Ph, A, H):
    G = np.einsum('rbc,rcp->rbp', W, A)
    HPh = np.einsum('pq,rbq->rbp', H, Ph)
    s = np.sum(W ** 2, axis=2)
    gHb = np.sum(G * HPh, axis=2); bHb = np.sum(Ph * HPh, axis=2)
    aa = np.sum(G * G, axis=2); bb = np.sum(Ph * Ph, axis=2); ab = np.sum(G * Ph, axis=2)
    return 2 * (-2 * gHb + s * bHb) + 2 * (aa * bb + ab ** 2) - 4 * s * ab * bb + s ** 2 * bb ** 2


def best_new_vector(Ys):
    """maximize sum_c (u^T Y_c u)^2 over unit u: candidates = eigenvectors of every Y_c, then ascent."""
    cands = []
    for Y in Ys:
        ev, V = np.linalg.eigh(Y)
        o = np.argsort(np.abs(ev))[::-1][:6]
        cands.append(V[:, o].T)
    Cd = np.vstack(cands + [rng.normal(size=(20, N))])
    Cd /= np.linalg.norm(Cd, axis=1, keepdims=True)
    q = np.einsum('kn,cnm,km->kc', Cd, Ys, Cd)
    gain = np.sum(q ** 2, axis=1)
    u = Cd[int(np.argmax(gain))]
    for _ in range(100):
        q = np.einsum('n,cnm,m->c', u, Ys, u)
        g = np.einsum('c,cnm,m->n', q, Ys, u)
        un = g / np.linalg.norm(g)
        if np.abs(un @ u) > 1 - 1e-12:
            break
        u = 0.5 * (u + un); u /= np.linalg.norm(u)
    q = np.einsum('n,cnm,m->c', u, Ys, u)
    return u, q


def err2(Af):
    H = Af.T @ Af - T64
    return float(np.sum(H * H))


def refit(U, W, iters):
    p = (jnp.asarray(U, jnp.float32), jnp.asarray(W, jnp.float32))
    p = lbfgs_run(f, p, iters, chunk=min(500, iters))
    return np.asarray(p[0], np.float64), np.asarray(p[1], np.float64)


z = np.load(a.inp)
U, W = z['U'].astype(np.float64), z['W'].astype(np.float64)
best = prob.exact(U, W)[0]
print('start', best, flush=True)
t0 = time.time()
for cyc in range(a.cycles):
    U1, W1 = U.copy(), W.copy()
    u, Ph, A, H = state(U1, W1)
    sc = drop_scores(W1, Ph, A, H)
    R, B, C = W1.shape
    for r in range(R):
        drop = np.argsort(sc[r])[:a.k]
        for b in drop:
            W1[r, b] = 0.0
    u, Ph, A, H = state(U1, W1)
    for r in range(R):
        drop = np.argsort(sc[r])[:a.k]
        for b in drop:
            HA = H @ A[r].T                                   # (P, C)
            Ys = np.stack([unpack(HA[:, c]) for c in range(C)])
            un, q = best_new_vector(Ys)
            ph = phi_of(un)
            d = -q                                            # descent direction for the copy weights
            # exact line search on t: A_r -> A_r + t d ph^T, i.e. H(t) = H + t S1 + t^2 S2 (quartic in t)
            g = A[r].T @ d; s = d @ d
            Hph = H @ ph
            gp, pp = g @ ph, ph @ ph
            c1 = 2 * (2 * g @ Hph)
            c2 = 2 * (g @ g * pp + gp ** 2) + 2 * s * (ph @ Hph)
            c3 = 2 * (2 * s * gp * pp)
            c4 = s ** 2 * pp ** 2
            roots = np.roots([4 * c4, 3 * c3, 2 * c2, c1])
            ts = [0.0] + [float(x.real) for x in roots if abs(x.imag) < 1e-12]
            vals = [c1 * t + c2 * t ** 2 + c3 * t ** 3 + c4 * t ** 4 for t in ts]
            best_t = ts[int(np.argmin(vals))]
            U1[r, b] = un; W1[r, b] = best_t * d
            A[r] += best_t * np.outer(d, ph)
            S1 = np.outer(g, ph); S1 = S1 + S1.T
            H += best_t * S1 + best_t ** 2 * s * np.outer(ph, ph)
    e_mid = prob.exact(U1, W1)[0]
    U1, W1 = refit(U1, W1, a.iters)
    e, D = prob.exact(U1, W1)
    keep = e < best
    print(f'cycle {cyc}: after regrow {1e3*e_mid:.3f}  after refit {1e3*e:.3f} mHa D={D:.2f} '
          f'{"KEEP" if keep else "revert"}  t={time.time()-t0:.0f}s', flush=True)
    if keep:
        U, W, best = U1, W1, e
        np.savez(a.out, U=U, W=W, err=e, D=D)
    else:
        # also refit the current solution a little so the comparison stays fair
        U, W = refit(U, W, a.iters // 2)
        best = min(best, prob.exact(U, W)[0])
