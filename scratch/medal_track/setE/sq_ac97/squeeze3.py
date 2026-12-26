"""squeeze2.py with a lowered E_gap target (26.12, setE/sq_ac97).  Original docstring:
squeeze.py plus the matching edge: keep the verifier's max-|overlap| assignment of the one-body rows unchanged.

error_1 pairs each one-body row with an eigenvector of h1' by linear_sum_assignment on |overlap|.  The public point
sits where a competing assignment B (found at a failed step) is almost as good as the used one A, so a tiny step
can flip A -> B and raise error_1.  This adds f = sum |o|[A] - sum |o|[B] as a fourth constraint held at its start
value (or raised by --f-gain), and re-checks the assignment after every step.

    python squeeze2.py MODEL.npz --fail FAILED_FIT.npz --e2 19.9999999 --out FIT.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import os

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment

jax.config.update('jax_enable_x64', True)
spec = importlib.util.spec_from_file_location('face', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'chem_refit_v25',
                                                                     'alfit_face.py'))
face = importlib.util.module_from_spec(spec); spec.loader.exec_module(face)

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('--out', required=True); ap.add_argument('--fail', required=True)
ap.add_argument('--e2', type=float, required=True, help='target error_2 in mHa')
ap.add_argument('--f-gain', type=float, default=0.0, help='raise the A-B overlap margin by this much')
ap.add_argument('--steps', type=int, default=4)
ap.add_argument('--gap-drop', type=float, default=0.0, help='lower the E_gap target by this many Ha')
ap.add_argument('--keep-e2', action='store_true', help='hold e2 at its start value (ignore --e2)')
ap.add_argument('--e1', type=float, default=None, help='target error_1 in mHa (default: hold)')
ap.add_argument('--gap-margin', type=float, default=None, help='target E_gap - 3.914898 in Ha (overrides --gap-drop)')
a = ap.parse_args()
md = np.load(a.model)
parts, perm_of, (R, B) = face.build(md)
v1 = jnp.asarray(md['v1']); h1b = jnp.asarray(md['h1_base']); u = jnp.asarray(md['u'])
U = u.reshape(R * B, -1)
w0 = np.asarray(md['w'], np.float64); W0 = np.asarray(md['W'], np.float64)
C = w0.shape[2]; nw = w0.size
H0 = W0 + w0.sum(1)
copy_sign = np.sign(w0.sum(1))
sw = jnp.asarray(np.where(w0 != 0, np.sign(w0), copy_sign[:, None, :]))
sH = jnp.asarray(np.where(H0 != 0, np.sign(H0), 1.0))
free = np.concatenate([(w0 != 0).ravel(), (H0 != 0).ravel()])
x = np.concatenate([w0.ravel(), H0.ravel()])


def unpack(z):
    return z[:nw].reshape(R, B, C), z[nw:].reshape(R, C)


def h1p_of(z):
    w, H = unpack(z)
    W = H - w.sum(1)
    alpha = jnp.einsum('rc,rbc->rb', W, w).reshape(-1)
    return h1b - (U * alpha[:, None]).T @ U


def assignment(z):
    h = np.asarray(h1p_of(jnp.asarray(z)))
    ev, evec = np.linalg.eigh(h)
    ov = np.abs(np.asarray(v1) @ evec)
    qi, ii = linear_sum_assignment(-ov)
    perm = np.empty(len(qi), int); perm[qi] = ii
    return perm, ev, ov


permA, evA, ovA = assignment(x)
f_fail = np.load(a.fail)
xf = np.concatenate([np.asarray(f_fail['w']).ravel(), (np.asarray(f_fail['W']) + np.asarray(f_fail['w']).sum(1)).ravel()])
permB, evB, ovB = assignment(xf)
diff = np.where(permA != permB)[0]
print('rows whose eigenvector changes A -> B:', diff.tolist(), 'A', permA[diff].tolist(), 'B', permB[diff].tolist())
print('their eigenvalues (Ha):', [float(evA[k]) for k in permA[diff]])
rows = np.arange(len(permA))
print(f'overlap sum A {ovA[rows, permA].sum():.12f}  B {ovA[rows, permB].sum():.12f}  (at start)')
perm = jnp.asarray(permA)
# split A -> B into cycles of rows, one constraint each
cycles, seen = [], set()
for r0 in diff:
    if r0 in seen: continue
    cyc, r1 = [], int(r0)
    while r1 not in seen:
        seen.add(r1); cyc.append(r1)
        r1 = int(np.where(permA == permB[r1])[0][0])
    cycles.append(jnp.asarray(cyc))
print('cycles', [np.asarray(c).tolist() for c in cycles],
      'margins', [float(ovA[np.asarray(c), permA[np.asarray(c)]].sum() - ovA[np.asarray(c), permB[np.asarray(c)]].sum()) for c in cycles])
iA = jnp.asarray(permA); iB = jnp.asarray(permB); jr = jnp.asarray(rows)


def metrics(z):
    w, H = unpack(z)
    e1, e2, gap, le, Lam = parts(w, H, sw, sH, perm)
    _, evec = jnp.linalg.eigh(h1p_of(z))
    ov = jnp.abs(v1 @ evec)
    fs = [jnp.sum(ov[c, iA[c]]) - jnp.sum(ov[c, iB[c]]) for c in cycles]
    return jnp.stack([1e3 * e1, 1e3 * e2, gap] + fs), le, Lam


g_fn = jax.jit(lambda z: metrics(z)[0])
J_fn = jax.jit(jax.jacrev(lambda z: metrics(z)[0]))
g0, le0, L0 = metrics(jnp.asarray(x)); g0 = np.asarray(g0)
gap_t = (face.E_GAP_FLOOR + a.gap_margin) if a.gap_margin is not None else g0[2] - a.gap_drop
target = np.concatenate([[g0[0] if a.e1 is None else a.e1, g0[1] if a.keep_e2 else a.e2, gap_t], g0[3:] + a.f_gain])
print('targets e1 %.15f e2 %.15f gap %.15f' % tuple(target[:3]))
print(f'start  e1 {g0[0]:.15f}  e2 {g0[1]:.15f}  gap {g0[2]:.15f}  f {g0[3:]}  lambda_eff {float(le0):.15f}')
for k in range(a.steps):
    g = np.asarray(g_fn(jnp.asarray(x)))
    J = np.asarray(J_fn(jnp.asarray(x)))[:, free]
    d = np.zeros_like(x)
    d[free] = J.T @ np.linalg.solve(J @ J.T, target - g)
    x = x + d
    gn, le, Lam = metrics(jnp.asarray(x))
    pk, _, ovk = assignment(x)
    print(f'step {k}: e1 {float(gn[0]):.15f}  e2 {float(gn[1]):.15f}  gap {float(gn[2]):.15f}  f {np.asarray(gn[3:])}  '
          f'lambda_eff {float(le):.15f}  |d| {np.abs(d).max():.3e}  assignment same as A: {bool(np.all(pk == permA))}')
w, H = unpack(x)
assert np.all(np.sign(w)[w0 != 0] == np.sign(w0)[w0 != 0]) and np.all(w[w0 == 0] == 0), 'sign face left'
np.savez(a.out, w=w, W=H - w.sum(1))
print(f'lambda_eff change {float(le) - float(le0):+.3e}; wrote {a.out}')
