"""Levenberg-Marquardt with CG (Hessian-free Gauss-Newton) for error_2 on (U, w), f32 GPU.

r(theta) = A'^T A' - T' (P x P);  step: (J^T J + mu I) d = -J^T r - kappa grad D,  CG on J^T J v via jvp/vjp.
    python lm.py IN.npz OUT.npz --steps 300 --cg 60 --kappa 1e-5
"""
from __future__ import annotations
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--steps', type=int, default=300)
ap.add_argument('--cg', type=int, default=60)
ap.add_argument('--mu', type=float, default=1e-2)
ap.add_argument('--kappa', type=float, default=1e-5)
ap.add_argument('--exact-every', type=int, default=10)
ap.add_argument('--f64', action='store_true')
a = ap.parse_args()
import jax
if a.f64:
    jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from fitlib import Problem

prob = Problem(jnp.float64 if a.f64 else jnp.float32)
dt = prob.dtype
z = np.load(a.inp)
U0 = np.asarray(z['U'], np.float64); W0 = np.asarray(z['W'], np.float64)
U0 = U0 / np.linalg.norm(U0, axis=2, keepdims=True)
shapes = [U0.shape, W0.shape]
sizes = [U0.size, W0.size]


def unflat(x):
    return x[:sizes[0]].reshape(shapes[0]), x[sizes[0]:].reshape(shapes[1])


def resid(x):
    U, W = unflat(x)
    A = prob.A(U, W)
    return A.T @ A - prob.T


def Dw(x):
    return prob.Dw(unflat(x)[1])


@jax.jit
def lossgrad(x):
    r, vjp = jax.vjp(resid, x)
    g = 2 * vjp(r)[0] + a.kappa * jax.grad(Dw)(x)
    return jnp.sum(r * r) + a.kappa * Dw(x), g


@jax.jit
def loss(x):
    r = resid(x)
    return jnp.sum(r * r) + a.kappa * Dw(x)


@jax.jit
def solve(x, g, mu):
    _, jvp_fn = jax.linearize(resid, x)
    _, vjp_fn = jax.vjp(resid, x)

    def mv(v):
        return 2 * vjp_fn(jvp_fn(v))[0] + mu * v
    # CG on mv(d) = -g
    d = jnp.zeros_like(g); r = -g; p = r; rs = jnp.vdot(r, r)

    def body(i, c):
        d, r, p, rs = c
        Ap = mv(p)
        al = rs / jnp.vdot(p, Ap)
        d = d + al * p; r = r - al * Ap
        rs2 = jnp.vdot(r, r)
        p = r + (rs2 / rs) * p
        return d, r, p, rs2
    d, r, p, rs = jax.lax.fori_loop(0, a.cg, body, (d, r, p, rs))
    return d


x = jnp.asarray(np.concatenate([U0.ravel(), W0.ravel()]), dt)
mu = a.mu
L, g = lossgrad(x)
t0 = time.time()
best = 1e9
for step in range(1, a.steps + 1):
    d = solve(x, g, mu)
    xn = x + d
    Ln = loss(xn)
    # predicted reduction is positive for a GN step; accept on actual decrease
    if Ln < L:
        x, L = xn, Ln
        L, g = lossgrad(x)
        mu = max(mu / 3, 1e-9)
        acc = True
    else:
        mu *= 4
        acc = False
    line = f'step {step:4d} t={time.time()-t0:6.0f}s loss={float(L):.6e} mu={mu:.2e} {"acc" if acc else "rej"}'
    if step % a.exact_every == 0 or step == a.steps:
        U, W = (np.asarray(t, np.float64) for t in unflat(x))
        e, D = prob.exact(U, W)
        line += f'  error_2={1e3*e:.3f} mHa D={D:.2f}'
        if e < best:
            best = e
            np.savez(a.out, U=U, W=W, err=e, D=D)
    print(line, flush=True)
