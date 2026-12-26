"""Move a KKT weight point along its active constraints to new constraint levels (Newton on the three constraints).

At a KKT point of min lambda_eff s.t. e1, e2 <= lim, E_gap >= floor, the first-order change of lambda_eff for new
levels is -sum mu_i * delta_i.  Here e1 and E_gap stay at the start values and only e2 moves to its target, by
minimum-norm steps d = J^T (J J^T)^-1 (target - g) on the free variables of the sign face (zeros stay zero).

    python squeeze.py MODEL.npz --e2 19.9999999 --out FIT.npz      (e2 target in mHa)
"""
from __future__ import annotations

import argparse
import importlib.util
import os

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)
spec = importlib.util.spec_from_file_location('face', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                     'alfit_face.py'))
face = importlib.util.module_from_spec(spec); spec.loader.exec_module(face)

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('--out', required=True)
ap.add_argument('--e2', type=float, required=True, help='target error_2 in mHa')
ap.add_argument('--steps', type=int, default=4)
a = ap.parse_args()
md = np.load(a.model)
parts, perm_of, (R, B) = face.build(md)
w0 = np.asarray(md['w'], np.float64); W0 = np.asarray(md['W'], np.float64)
C = w0.shape[2]; nw = w0.size
H0 = W0 + w0.sum(1)
copy_sign = np.sign(w0.sum(1))
sw = jnp.asarray(np.where(w0 != 0, np.sign(w0), copy_sign[:, None, :]))
sH = jnp.asarray(np.where(H0 != 0, np.sign(H0), 1.0))
free = np.concatenate([(w0 != 0).ravel(), (H0 != 0).ravel()])
x = np.concatenate([w0.ravel(), H0.ravel()])
perm = jnp.asarray(perm_of(w0, H0))


def unpack(z):
    return z[:nw].reshape(R, B, C), z[nw:].reshape(R, C)


def metrics(z):
    w, H = unpack(z)
    e1, e2, gap, le, Lam = parts(w, H, sw, sH, perm)
    return jnp.stack([1e3 * e1, 1e3 * e2, gap]), le, Lam


g_fn = jax.jit(lambda z: metrics(z)[0])
J_fn = jax.jit(jax.jacrev(lambda z: metrics(z)[0]))
g0, le0, L0 = metrics(jnp.asarray(x))
g0 = np.asarray(g0)
target = np.array([g0[0], a.e2, g0[2]])
print(f'start  e1 {g0[0]:.15f} mHa  e2 {g0[1]:.15f} mHa  gap {g0[2]:.15f}  lambda_eff {float(le0):.15f}  Lambda {float(L0):.12f}')
for k in range(a.steps):
    g = np.asarray(g_fn(jnp.asarray(x)))
    J = np.asarray(J_fn(jnp.asarray(x)))[:, free]
    r = target - g
    d = np.zeros_like(x)
    d[free] = J.T @ np.linalg.solve(J @ J.T, r)
    x = x + d
    gn, le, Lam = metrics(jnp.asarray(x))
    print(f'step {k}: e1 {float(gn[0]):.15f}  e2 {float(gn[1]):.15f}  gap {float(gn[2]):.15f}  '
          f'lambda_eff {float(le):.15f}  Lambda {float(Lam):.12f}  |d| {np.abs(d).max():.3e}')
w, H = unpack(x)
assert np.all(np.sign(w)[w0 != 0] == np.sign(w0)[w0 != 0]) and np.all(w[w0 == 0] == 0), 'sign face left'
assert np.all(np.sign(H)[H0 != 0] == np.sign(H0)[H0 != 0])
np.savez(a.out, w=w, W=H - w.sum(1))
print(f'lambda_eff change {float(le) - float(le0):+.3e}; wrote {a.out}')
