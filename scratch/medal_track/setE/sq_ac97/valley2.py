"""valley.py with the full error_1 assignment guarded (26.12, setE/sq_ac97).

valley.py found lambda_eff -1.3e-7 from ac97465f, but by flipping the verifier's row-eigenvector assignment
(official error_1 20.25 mHa).  Here every candidate is checked with the verifier's own matching
(linear_sum_assignment on |overlap|); a flip adds the competing cycles as constraints
    f_c = sum |o|[c, A] - sum |o|[c, B] >= f_min
(inequalities: active only when f_c < 2 f_min), and the step is redone.  e1, e2 and E_gap are held at targets.

    python valley2.py MODEL.npz --out FIT.npz [--iters 8] [--fmin 1e-7] [--e1 MHA] [--e2 MHA] [--gap-margin HA]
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
ap.add_argument('model'); ap.add_argument('--out', required=True)
ap.add_argument('--iters', type=int, default=8)
ap.add_argument('--fmin', type=float, default=1e-7)
ap.add_argument('--e1', type=float, default=None); ap.add_argument('--e2', type=float, default=None)
ap.add_argument('--gap-margin', type=float, default=None)
ap.add_argument('--fail', default=None, help='optional failed fit whose assignment seeds the cycle list')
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
    return perm


permA = assignment(x)
perm = jnp.asarray(permA)
cycles = []          # list of (rows, cols_B) with cols_A = permA[rows]


def add_cycles(permB):
    diff = np.where(permA != permB)[0]
    seen, new = set(), 0
    for r0 in diff:
        if r0 in seen: continue
        cyc, r1 = [], int(r0)
        while r1 not in seen:
            seen.add(r1); cyc.append(r1)
            r1 = int(np.where(permA == permB[r1])[0][0])
        key = tuple(sorted(cyc))
        if all(tuple(sorted(c[0].tolist())) != key for c in cycles):
            cycles.append((np.array(cyc), permB[np.array(cyc)])); new += 1
    return new


if a.fail:
    f_fail = np.load(a.fail)
    xf = np.concatenate([np.asarray(f_fail['w']).ravel(), (np.asarray(f_fail['W']) + np.asarray(f_fail['w']).sum(1)).ravel()])
    add_cycles(assignment(xf))


def build_fns():
    cyc = [(jnp.asarray(r), jnp.asarray(permA[r]), jnp.asarray(b)) for r, b in cycles]

    def cons_and_le(z):
        w, H = unpack(z)
        e1, e2, gap, le, Lam = parts(w, H, sw, sH, perm)
        _, evec = jnp.linalg.eigh(h1p_of(z))
        ov = jnp.abs(v1 @ evec)
        fs = [jnp.sum(ov[r, ca]) - jnp.sum(ov[r, cb]) for r, ca, cb in cyc]
        return jnp.stack([1e3 * e1, 1e3 * e2, gap] + fs), le
    return (jax.jit(lambda z: cons_and_le(z)[0]), jax.jit(lambda z: cons_and_le(z)[1]),
            jax.jit(jax.jacrev(lambda z: cons_and_le(z)[0])), jax.jit(jax.grad(lambda z: cons_and_le(z)[1])))


c_fn, le_fn, J_fn, g_fn = build_fns()
c0 = np.asarray(c_fn(jnp.asarray(x))); le0 = float(le_fn(jnp.asarray(x)))
t3 = c0[:3].copy()
if a.e1 is not None: t3[0] = a.e1
if a.e2 is not None: t3[1] = a.e2
if a.gap_margin is not None: t3[2] = face.E_GAP_FLOOR + a.gap_margin
print(f'start lambda_eff {le0:.15f}  e1/e2/gap {c0[:3]}  cycles {len(cycles)} f {c0[3:]}', flush=True)
print(f'targets {t3}  f_min {a.fmin}', flush=True)


def active_rows(c):
    rows = [0, 1, 2] + [3 + k for k in range(len(cycles)) if c[3 + k] < 2 * a.fmin]
    r = np.zeros(len(rows))
    r[:3] = t3 - c[:3]
    for j, k in enumerate(rows[3:]):
        r[3 + j] = max(a.fmin * 1.5 - c[k], 0.0)
    return rows, r


def restore(y, steps=3):
    for _ in range(steps):
        c = np.asarray(c_fn(jnp.asarray(y)))
        rows, r = active_rows(c)
        J = np.asarray(J_fn(jnp.asarray(y)))[rows][:, free]
        d = np.zeros_like(y)
        d[free] = J.T @ np.linalg.solve(J @ J.T, r)
        y = y + d
    return y


def feasible(y, c):
    return bool(c[0] <= t3[0] + 1e-10 and c[1] <= t3[1] + 5e-10 and c[2] >= t3[2] - 1e-12
                and np.all(c[3:] >= a.fmin * 0.999) and np.all(np.sign(y[free]) == sgn[free]))


best_le = le0; best_x = x.copy()
x = restore(x)
it = 0
while it < a.iters:
    c = np.asarray(c_fn(jnp.asarray(x)))
    rows, _ = active_rows(c)
    g = np.asarray(g_fn(jnp.asarray(x)))[free]
    J = np.asarray(J_fn(jnp.asarray(x)))[rows][:, free]
    p = g - J.T @ np.linalg.solve(J @ J.T, J @ g)
    pn = np.linalg.norm(p)
    step = np.zeros_like(x); step[free] = p / pn
    xs, ss = x[free], step[free]
    with np.errstate(divide='ignore', invalid='ignore'):
        lim = np.where(ss * np.sign(xs) > 0, np.abs(xs) / np.abs(ss), np.inf)
    t = 0.9 * float(np.min(lim))
    print(f'iter {it}: |P grad| {pn:.3e}  active {rows[3:]}  face limit {t / 0.9:.3e}  cycles {len(cycles)}', flush=True)
    cand, flipped = [], False
    for _ in range(16):
        y = restore(x - t * step)
        cy = np.asarray(c_fn(jnp.asarray(y))); le = float(le_fn(jnp.asarray(y)))
        py = assignment(y)
        same = bool(np.all(py == permA))
        if not same:
            n_new = add_cycles(py)
            print(f'   t {t:.3e}: assignment flips ({int((py != permA).sum())} rows), {n_new} new cycles', flush=True)
            if n_new:
                flipped = True; break
        feas = same and feasible(y, cy)
        cand.append((le, t, feas, y))
        print(f'   t {t:.3e}: lambda_eff {le:.15f} ({le - best_le:+.3e})  feasible {feas}', flush=True)
        t /= 3.0
    if flipped:
        c_fn, le_fn, J_fn, g_fn = build_fns()
        x = restore(x)
        continue                                      # redo this iteration with the new constraints
    good = [cd for cd in cand if cd[2]]
    if not good:
        print('no feasible step'); break
    le, t, _, y = min(good, key=lambda cd: cd[0])
    if le >= best_le - 1e-13:
        print('no improvement'); break
    x = y; best_le, best_x = le, y.copy()
    cx = np.asarray(c_fn(jnp.asarray(x)))
    print(f'iter {it} accepted t {t:.3e}: lambda_eff {le:.15f} ({le - le0:+.3e})  e1 {cx[0]:.15f}  e2 {cx[1]:.15f}  '
          f'gap {cx[2]:.15f}  f {cx[3:]}', flush=True)
    it += 1
w, H = unpack(best_x)
assert np.all(np.sign(w)[w0 != 0] == np.sign(w0)[w0 != 0]) and np.all(w[w0 == 0] == 0), 'sign face left'
assert np.all(assignment(best_x) == permA), 'assignment changed'
np.savez(a.out, w=w, W=H - w.sum(1))
print(f'lambda_eff {best_le:.15f} ({best_le - le0:+.3e} from start); wrote {a.out}')
