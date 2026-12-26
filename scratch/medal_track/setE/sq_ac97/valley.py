"""Projected-gradient descent of lambda_eff along the constraint manifold at fixed words (26.12, setE/sq_ac97).

ac97465f differs from c51abff3/5c13661a by up to 2.6e-5 in W on the same sign face and is 8e-10 better at equal
margins, so the face has a shallow valley that squeeze2 (Newton on the constraints only) does not follow.  Here:
    p = P grad(lambda_eff),  P = projector onto the null space of the constraint Jacobian (free variables only),
    y(t) = x - t p, then Newton restoration of (e1, e2, E_gap, assignment-cycle margins) to their targets,
then keep the best t.  Same metrics as squeeze3.py (alfit_face.build), signs and zeros of the start are kept.

    python valley.py MODEL.npz --fail FAILED_FIT.npz --out FIT.npz [--iters 6] [--e1 MHA] [--e2 MHA] [--gap-margin HA]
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
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('face', os.path.join(here, '..', '..', '..', 'chem_refit_v25', 'alfit_face.py'))
face = importlib.util.module_from_spec(spec); spec.loader.exec_module(face)

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('--out', required=True); ap.add_argument('--fail', required=True)
ap.add_argument('--iters', type=int, default=6)
ap.add_argument('--e1', type=float, default=None, help='target error_1 in mHa (default: start value)')
ap.add_argument('--e2', type=float, default=None, help='target error_2 in mHa (default: start value)')
ap.add_argument('--gap-margin', type=float, default=None, help='target E_gap - floor in Ha (default: start value)')
ap.add_argument('--tmax', type=float, default=1e3)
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
sgn = np.concatenate([np.sign(w0).ravel(), np.sign(H0).ravel()])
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
    return perm, ov


permA, ovA = assignment(x)
f_fail = np.load(a.fail)
xf = np.concatenate([np.asarray(f_fail['w']).ravel(), (np.asarray(f_fail['W']) + np.asarray(f_fail['w']).sum(1)).ravel()])
permB, _ = assignment(xf)
diff = np.where(permA != permB)[0]
cycles, seen = [], set()
for r0 in diff:
    if r0 in seen: continue
    cyc, r1 = [], int(r0)
    while r1 not in seen:
        seen.add(r1); cyc.append(r1)
        r1 = int(np.where(permA == permB[r1])[0][0])
    cycles.append(jnp.asarray(cyc))
iA = jnp.asarray(permA); iB = jnp.asarray(permB); perm = jnp.asarray(permA)
print('assignment cycles', [np.asarray(c).tolist() for c in cycles])


def cons_and_le(z):
    w, H = unpack(z)
    e1, e2, gap, le, Lam = parts(w, H, sw, sH, perm)
    _, evec = jnp.linalg.eigh(h1p_of(z))
    ov = jnp.abs(v1 @ evec)
    fs = [jnp.sum(ov[c, iA[c]]) - jnp.sum(ov[c, iB[c]]) for c in cycles]
    return jnp.stack([1e3 * e1, 1e3 * e2, gap] + fs), le


c_fn = jax.jit(lambda z: cons_and_le(z)[0])
le_fn = jax.jit(lambda z: cons_and_le(z)[1])
J_fn = jax.jit(jax.jacrev(lambda z: cons_and_le(z)[0]))
g_fn = jax.jit(jax.grad(lambda z: cons_and_le(z)[1]))
c0 = np.asarray(c_fn(jnp.asarray(x))); le0 = float(le_fn(jnp.asarray(x)))
target = c0.copy()
if a.e1 is not None: target[0] = a.e1
if a.e2 is not None: target[1] = a.e2
if a.gap_margin is not None: target[2] = face.E_GAP_FLOOR + a.gap_margin
nc = len(target)
print(f'start lambda_eff {le0:.15f}  c {c0[:3]}  f {c0[3:]}')
print(f'target            c {target[:3]}  f >= {target[3:]}')


def restore(y, steps=3):
    for _ in range(steps):
        c = np.asarray(c_fn(jnp.asarray(y)))
        r = target - c
        r[3:] = np.maximum(r[3:], 0.0)          # cycle margins: only push up if below the start value
        J = np.asarray(J_fn(jnp.asarray(y)))[:, free]
        d = np.zeros_like(y)
        d[free] = J.T @ np.linalg.solve(J @ J.T, r)
        y = y + d
    return y


def ok_face(y):
    return bool(np.all(np.sign(y[free]) == sgn[free]))


def report(tag, y):
    c = np.asarray(c_fn(jnp.asarray(y))); le = float(le_fn(jnp.asarray(y)))
    pk, _ = assignment(y)
    print(f'{tag}: lambda_eff {le:.15f} ({le - le0:+.3e})  e1 {c[0]:.15f}  e2 {c[1]:.15f}  gap {c[2]:.15f}  '
          f'f {c[3:]}  face {ok_face(y)}  assignment {bool(np.all(pk == permA))}', flush=True)
    return le, c


x = restore(x)
best_le, _ = report('restored start', x)
best_x = x.copy()
for it in range(a.iters):
    g = np.asarray(g_fn(jnp.asarray(x)))[free]
    J = np.asarray(J_fn(jnp.asarray(x)))[:, free]
    p = g - J.T @ np.linalg.solve(J @ J.T, J @ g)
    pn = np.linalg.norm(p)
    step = np.zeros_like(x); step[free] = p / pn
    # largest t that keeps every free variable on its side
    xs, ss = x[free], step[free]
    with np.errstate(divide='ignore', invalid='ignore'):
        lim = np.where(ss * np.sign(xs) > 0, np.abs(xs) / np.abs(ss), np.inf)
    tface = float(np.min(lim))
    print(f'iter {it}: |P grad| {pn:.3e}  |grad| {np.linalg.norm(g):.3e}  face limit t {tface:.3e}', flush=True)
    cand = []
    t = min(a.tmax, 0.9 * tface)
    for _ in range(14):
        y = restore(x - t * step)
        c = np.asarray(c_fn(jnp.asarray(y))); le = float(le_fn(jnp.asarray(y)))
        # tolerances ~ the metric noise: e1 1e-10 mHa, e2 5e-10 mHa (||T||^2 cancellation), E_gap 1e-12 Ha
        feas = (c[0] <= target[0] + 1e-10 and c[1] <= target[1] + 5e-10 and c[2] >= target[2] - 1e-12
                and np.all(c[3:] >= target[3:] - 1e-12) and ok_face(y))
        cand.append((le, t, feas, y))
        print(f'   t {t:.3e}: lambda_eff {le:.15f} ({le - best_le:+.3e})  feasible {feas}', flush=True)
        t /= 3.0
    good = [cnd for cnd in cand if cnd[2]]
    if not good:
        print('no feasible step'); break
    le, t, _, y = min(good, key=lambda c: c[0])
    if le >= best_le - 1e-13:
        print('no improvement'); break
    x = y; best_le, best_x = le, y.copy()
    report(f'iter {it} accepted t {t:.3e}', x)
w, H = unpack(best_x)
assert np.all(np.sign(w)[w0 != 0] == np.sign(w0)[w0 != 0]) and np.all(w[w0 == 0] == 0), 'sign face left'
np.savez(a.out, w=w, W=H - w.sum(1))
print(f'lambda_eff {best_le:.15f} ({best_le - le0:+.3e} from start); wrote {a.out}')
