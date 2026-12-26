"""Diagnostic: do exact standard-basis vectors absorb the 7-bit rounding damage?

Round every two-body vector of a continuous fit to the b7 lattice, then refit only the weights w, with and without
NE extra vectors e_i per group (exact on the lattice: all their angles are trivial).  If the e_i absorb most of the
damage, the sensitivity sits in the diagonal (pp) parts of the X_rc and an architecture with exact diagonal carriers
is worth building.

    python aug_test.py FIT.npz [--iters 3000] [--mode all|global|none]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chem_fit'))
from target import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('fit')
ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--mode', default='all')
ap.add_argument('--brot', type=int, default=7)
ap.add_argument('--cont', action='store_true', help='do not round (control)')
a = ap.parse_args()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

z = load(); T64 = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']; P = T64.shape[0]; N = 76
s = np.load(a.fit); W = np.asarray(s['W'], np.float64); edges = s['edges']; th = np.asarray(s['theta'], np.float64)
R, B, C = W.shape
Q = 2 ** (a.brot - 1)


def decode(t):
    ang = np.pi * t; v = np.zeros((t.shape[0], N)); v[:, 0] = 1
    co, si = np.cos(ang), np.sin(ang)
    for k, (p, c) in enumerate(edges):
        pv, cv = v[:, p].copy(), v[:, c].copy()
        v[:, p] = co[:, k] * pv - si[:, k] * cv; v[:, c] = si[:, k] * pv + co[:, k] * cv
    return v


u = decode(th if a.cont else np.rint(th * Q) / Q).reshape(R, B, N)
ph = u[:, :, ii] * u[:, :, jj] * sm                                   # (R,B,P)
groups = {'all': range(R), 'global': [R - 1], 'none': []}[a.mode]
NE = N
eye_ph = np.eye(N)[:, ii] * np.eye(N)[:, jj] * sm                      # (N,P): features of e_i
Bp = B + NE
PH = np.zeros((R, Bp, P)); PH[:, :B] = ph
mask = np.zeros((R, Bp, 1)); mask[:, :B] = 1
for r in groups:
    PH[r, B:] = eye_ph; mask[r, B:] = 1
w0 = np.zeros((R, Bp, C)); w0[:, :B] = W

PHj = jnp.asarray(PH, jnp.float32); Mj = jnp.asarray(mask, jnp.float32); Tj = jnp.asarray(T64, jnp.float32)


def loss(w):
    A = jnp.einsum('rbc,rbp->rcp', w * Mj, PHj).reshape(-1, P)
    H = A.T @ A - Tj
    return 1e4 * jnp.sum(H * H)


def err64(w):
    A = np.einsum('rbc,rbp->rcp', np.asarray(w, np.float64) * mask, PH).reshape(-1, P)
    return 1e3 * np.linalg.norm(A.T @ A - T64)


opt = optax.lbfgs(memory_size=30)
vg = optax.value_and_grad_from_state(loss)


@jax.jit
def run(x, st):
    def body(_, c):
        x, st = c
        v, g = vg(x, state=st)
        upd, st = opt.update(g, st, x, value=v, grad=g, value_fn=loss)
        return optax.apply_updates(x, upd), st
    return jax.lax.fori_loop(0, 250, body, (x, st))


x = jnp.asarray(w0, jnp.float32); st = opt.init(x); t0 = time.time()
print(f'mode {a.mode} {"continuous" if a.cont else "rounded b%d" % a.brot}: start {err64(x):.3f} mHa', flush=True)
for it in range(0, a.iters, 250):
    x, st = run(x, st)
    print(f'  {it + 250:5d} it  {err64(x):8.3f} mHa  [{time.time() - t0:.0f}s]', flush=True)
wf = np.asarray(x, np.float64) * mask
print('weight mass on e_i: %.3f of %.3f' % (np.abs(wf[:, B:]).sum(), np.abs(wf).sum()))
