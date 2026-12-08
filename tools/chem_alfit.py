"""Refit the chemistry weights w (R,B,C) and W (R,C) at fixed angle words: minimise lambda_eff subject to the
verifier's limits (error_1, error_2 <= 20 mHa, E_gap > 3.914898), by an augmented Lagrangian with L-BFGS (JAX).

The metrics are the exact formulas of verifiers/dfthcsos/scoreinfra/dfthc_math.py on the arrays written by
`tools/chem_wfit.py dump` (two-body Gram blocks, so error_2 costs milliseconds).  The eigenvalue matching of
error_1 is held fixed inside each inner solve and refreshed between solves.

    ~/venv-jax/bin/python tools/chem_alfit.py model.npz --w0 start_w.npy --W0 start_W.npy --out fit.npz
"""
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

jax.config.update('jax_enable_x64', True)
E_GAP_FLOOR = 3.914898


def build(md):
    G, Tm, T2 = jnp.asarray(md['G']), jnp.asarray(md['Tm']), float(md['T2'])
    u, v1, h1b = jnp.asarray(md['u']), jnp.asarray(md['v1']), jnp.asarray(md['h1_base'])
    ecore, eta, beta1, E_up = [float(x) for x in md['consts']]
    R, B, N = u.shape
    U = u.reshape(R * B, N)

    def e2sq(w):
        GW = jnp.einsum('rsab,sbd->rsad', G, w)
        Sm = jnp.einsum('rac,rsad->rscd', w, GW)
        return jnp.sum(Sm * Sm) - 2 * jnp.sum(w * jnp.einsum('rab,rbc->rac', Tm, w)) + T2

    def h1p(w, W):
        alpha = jnp.einsum('rc,rbc->rb', W, w).reshape(-1)
        return h1b - (U * alpha[:, None]).T @ U

    def parts(w, W, perm):
        h = h1p(w, W)
        ev = jnp.linalg.eigvalsh(h)          # eigenvalues only: their gradient stays finite at degeneracies
        lam = ev[perm]
        h1q = jnp.einsum('j,jp,jq->pq', lam, v1, v1)
        e1 = jnp.sqrt(jnp.sum((h1q - h) ** 2))
        e2 = jnp.sqrt(jnp.maximum(e2sq(w), 0.0))
        lam_h1 = jnp.sum(jnp.abs(ev))
        wB = W + w.sum(1)
        lam_h2 = 0.25 * jnp.sum((jnp.abs(w).sum(1) + jnp.abs(wB)) ** 2)
        Lam = lam_h1 + lam_h2
        E_SOS = ecore - eta * beta1 - (lam_h1 - jnp.sum(ev)) - 0.5 * jnp.sum(W ** 2)
        E_gap = E_up - E_SOS
        le = jnp.sqrt(E_gap * (2 * Lam - E_gap))
        return e1, e2, E_gap, le, Lam

    def perm_of(w, W):
        h = np.asarray(h1p(jnp.asarray(w), jnp.asarray(W)))
        ev, evec = np.linalg.eigh(h)
        qi, ii = linear_sum_assignment(-np.abs(np.asarray(v1) @ evec))
        perm = np.empty(N, int); perm[qi] = ii
        return perm

    return parts, perm_of, (R, B)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('model')
    ap.add_argument('--w0'); ap.add_argument('--W0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=2e-6, help='mHa kept below the 20 mHa limits')
    ap.add_argument('--gap-margin', type=float, default=2e-8, help='Ha kept above the E_gap floor')
    ap.add_argument('--outer', type=int, default=30)
    ap.add_argument('--inner', type=int, default=400)
    ap.add_argument('--rho', type=float, default=10.0)
    ap.add_argument('--scale', type=float, default=1e-5, help='optimiser works on (x - x0) / scale')
    a = ap.parse_args()
    md = np.load(a.model)
    parts, perm_of, (R, B) = build(md)
    w = np.load(a.w0) if a.w0 else md['w']
    W = np.load(a.W0) if a.W0 else md['W']
    C = w.shape[2]
    if W.shape[1] != C:
        raise SystemExit(f'W has {W.shape[1]} copies, w has {C}')
    nw = w.size
    lim = 20.0 - a.margin

    def unpack(x):
        return x[:nw].reshape(R, B, C), x[nw:].reshape(R, C)

    def cons(x, perm):
        e1, e2, gap, le, _ = parts(*unpack(x), perm)
        return le, jnp.stack([1e3 * e1 - lim, 1e3 * e2 - lim, 1e3 * (E_GAP_FLOOR + a.gap_margin - gap)])

    mu = np.zeros(3); rho = a.rho
    x = np.concatenate([w.ravel(), W.ravel()])
    best = None
    for it in range(a.outer):
        perm = jnp.asarray(perm_of(*unpack(x)))

        def lag(xj):
            le, g = cons(xj, perm)
            return le + jnp.sum(0.5 * rho * jnp.maximum(0.0, g + mu / rho) ** 2 - mu ** 2 / (2 * rho))

        vg = jax.jit(jax.value_and_grad(lag))
        x0 = x.copy()

        def fg(z):
            v, g = vg(jnp.asarray(x0 + a.scale * z))
            return float(v), np.asarray(g, dtype=np.float64) * a.scale

        res = minimize(fg, np.zeros_like(x0), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=a.inner, maxcor=40, ftol=1e-16, gtol=1e-14))
        x = x0 + a.scale * res.x
        perm2 = jnp.asarray(perm_of(*unpack(x)))
        le, g = cons(jnp.asarray(x), perm2)
        le, g = float(le), np.asarray(g)
        feas = bool(np.all(g <= 0))
        if feas and (best is None or le < best[0]):
            best = (le, x.copy())
        print(f'outer {it:2d}: lambda_eff {le:.9f}  e1-lim {g[0]:+.6f}  e2-lim {g[1]:+.6f}  gapfloor-gap(mHa) {g[2]:+.6f}  '
              f'feasible {feas}  mu {np.round(mu, 4)}  rho {rho:g}  (nit {res.nit})', flush=True)
        mu = np.maximum(0.0, mu + rho * g)
        if np.max(g) > 0 and it % 3 == 2:
            rho = min(rho * 2, 1e4)
    if best is None:
        print('no feasible point found'); best = (le, x)
    w, W = unpack(best[1])
    np.savez(a.out, w=np.asarray(w), W=np.asarray(W))
    print(f'best feasible lambda_eff {best[0]:.9f}; wrote {a.out}')


if __name__ == '__main__':
    main()
