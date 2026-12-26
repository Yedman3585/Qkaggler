"""Active-set weight refit at fixed words: minimise lambda_eff on a fixed sign face, then release zeros.

Variables are w (R,B,C) and H = H2_I (R,C), with W = H - sum_b w, so every one-norm kink of Lambda is a simple bound:
on the face, |w| = s*w and |H| = sH*H with fixed signs, and L-BFGS-B keeps each variable on its side (zeros stay
fixed until released).  Constraints e1, e2 <= 20 mHa - margin and E_gap >= floor + gap_margin by an augmented
Lagrangian whose multipliers start from a least-squares KKT fit at the start point.  Metrics are the formulas of
tools/chem_alfit.py (verifiers/dfthcsos/scoreinfra/dfthc_math.py) on the arrays of `tools/chem_wfit.py dump`.

    python alfit_face.py MODEL.npz --out FIT.npz [--margin 1e-6] [--gap-margin 1e-9] [--rounds 4] [--outer 12]

FIT.npz holds w and W (= H - sum_b w), the format of tools/chem_alfit.py, for make_npz.py.
"""
from __future__ import annotations

import argparse
import time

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

    def parts(w, H, sw, sH, perm):
        W = H - w.sum(1)
        h = h1p(w, W)
        ev = jnp.linalg.eigvalsh(h)
        lam = ev[perm]
        h1q = jnp.einsum('j,jp,jq->pq', lam, v1, v1)
        e1 = jnp.sqrt(jnp.sum((h1q - h) ** 2))
        e2 = jnp.sqrt(jnp.maximum(e2sq(w), 0.0))
        lam_h1 = jnp.sum(jnp.abs(ev))
        lam_h2 = 0.25 * jnp.sum(((sw * w).sum(1) + sH * H) ** 2)
        Lam = lam_h1 + lam_h2
        E_SOS = ecore - eta * beta1 - (lam_h1 - jnp.sum(ev)) - 0.5 * jnp.sum(W ** 2)
        E_gap = E_up - E_SOS
        le = jnp.sqrt(E_gap * (2 * Lam - E_gap))
        return e1, e2, E_gap, le, Lam

    def perm_of(w, H):
        W = np.asarray(H) - np.asarray(w).sum(1)
        h = np.asarray(h1p(jnp.asarray(w), jnp.asarray(W)))
        ev, evec = np.linalg.eigh(h)
        qi, ii = linear_sum_assignment(-np.abs(np.asarray(v1) @ evec))
        perm = np.empty(N, int); perm[qi] = ii
        return perm

    return parts, perm_of, (R, B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=1e-6, help='mHa below the 20 mHa limits')
    ap.add_argument('--gap-margin', type=float, default=1e-9, help='Ha above the E_gap floor')
    ap.add_argument('--rounds', type=int, default=4, help='face solves; zeros are released between them')
    ap.add_argument('--outer', type=int, default=12)
    ap.add_argument('--inner', type=int, default=300)
    ap.add_argument('--rho', type=float, default=100.0)
    ap.add_argument('--scale', type=float, default=1e-5)
    ap.add_argument('--release', type=int, default=500, help='zeros released per round (most negative slope)')
    a = ap.parse_args()
    md = np.load(a.model)
    parts, perm_of, (R, B) = build(md)
    w0 = np.asarray(md['w'], np.float64); W0 = np.asarray(md['W'], np.float64)
    C = w0.shape[2]
    H0 = W0 + w0.sum(1)
    nw = w0.size
    lim = 20.0 - a.margin
    # copy sign: every copy of the start point is single-signed
    copy_sign = np.sign(w0.sum(1))                        # (R, C)
    sw = np.where(w0 != 0, np.sign(w0), copy_sign[:, None, :])
    sH = np.where(H0 != 0, np.sign(H0), 1.0)
    free_w = w0 != 0                                       # zeros start fixed
    free_H = H0 != 0

    def unpack(x):
        return x[:nw].reshape(R, B, C), x[nw:].reshape(R, C)

    def cons(x, perm, swj, sHj):
        w, H = unpack(x)
        e1, e2, gap, le, Lam = parts(w, H, swj, sHj, perm)
        return le, jnp.stack([1e3 * e1 - lim, 1e3 * e2 - lim, 1e3 * (E_GAP_FLOOR + a.gap_margin - gap)]), Lam

    x = np.concatenate([w0.ravel(), H0.ravel()])
    perm = jnp.asarray(perm_of(*unpack(x)))
    swj, sHj = jnp.asarray(sw), jnp.asarray(sH)
    le0, g0, L0 = cons(jnp.asarray(x), perm, swj, sHj)
    print(f'start lambda_eff {float(le0):.12f}  Lambda {float(L0):.10f}  g {np.asarray(g0)}', flush=True)
    best = (float(le0), x.copy()) if np.all(np.asarray(g0) <= 0) else None

    # KKT multipliers at the start: grad le + sum mu_i grad g_i = 0 on the free variables (least squares, mu >= 0)
    def jac_all(xj):
        f = lambda z: cons(z, perm, swj, sHj)[0]
        gf = jax.grad(f)(xj)
        Jg = jax.jacrev(lambda z: cons(z, perm, swj, sHj)[1])(xj)
        return np.asarray(gf), np.asarray(Jg)

    for rnd in range(a.rounds):
        free = np.concatenate([free_w.ravel(), free_H.ravel()])
        gf, Jg = jac_all(jnp.asarray(x))
        A = Jg[:, free].T; bvec = -gf[free]
        mu = np.maximum(0.0, np.linalg.lstsq(A, bvec, rcond=None)[0])
        res_kkt = np.linalg.norm(A @ mu - bvec) / max(np.linalg.norm(bvec), 1e-300)
        print(f'round {rnd}: free {int(free.sum())}  KKT mu {mu}  rel residual {res_kkt:.3e}', flush=True)
        rho = a.rho
        lo = np.where(free, np.where(np.concatenate([sw.ravel(), sH.ravel()]) > 0, 0.0, -np.inf), 0.0)
        hi = np.where(free, np.where(np.concatenate([sw.ravel(), sH.ravel()]) > 0, np.inf, 0.0), 0.0)
        for it in range(a.outer):
            def lag(xj, mu=mu, rho=rho):
                le, g, _ = cons(xj, perm, swj, sHj)
                return le + jnp.sum(0.5 * rho * jnp.maximum(0.0, g + mu / rho) ** 2 - mu ** 2 / (2 * rho))
            vg = jax.jit(jax.value_and_grad(lag))
            x0 = x.copy()
            # z = (x - x0) / scale, bounds keep x on its side; fixed zeros have lo = hi = 0 and x0 = 0
            bl = (lo - x0) / a.scale; bh = (hi - x0) / a.scale
            bl = np.where(np.isfinite(bl), bl, None); bh = np.where(np.isfinite(bh), bh, None)
            bounds = list(zip(bl, bh))
            def fg(z):
                v, g = vg(jnp.asarray(x0 + a.scale * z))
                return float(v), np.asarray(g, dtype=np.float64) * a.scale
            t = time.time()
            r = minimize(fg, np.zeros_like(x0), jac=True, method='L-BFGS-B', bounds=bounds,
                         options=dict(maxiter=a.inner, maxcor=40, ftol=1e-18, gtol=1e-15))
            x = x0 + a.scale * r.x
            perm = jnp.asarray(perm_of(*unpack(x)))
            le, g, Lam = cons(jnp.asarray(x), perm, swj, sHj)
            le, g = float(le), np.asarray(g)
            feas = bool(np.all(g <= 0))
            if feas and (best is None or le < best[0]):
                best = (le, x.copy())
            print(f'  outer {it:2d}: lambda_eff {le:.12f}  Lambda {float(Lam):.10f}  g {g}  feasible {feas}  '
                  f'mu {mu}  rho {rho:g}  nit {r.nit}  {time.time() - t:.0f}s', flush=True)
            mu = np.maximum(0.0, mu + rho * g)
            if np.max(g) > 0 and it % 3 == 2:
                rho = min(rho * 2, 1e6)
        if best is not None:
            x = best[1].copy()
        # release test: slope of the Lagrangian when a fixed zero leaves on its copy's side
        if rnd == a.rounds - 1:
            break
        def lag0(xj):
            le, g, _ = cons(xj, perm, swj, sHj)
            return le + jnp.sum(mu * g)
        gl = np.asarray(jax.grad(lag0)(jnp.asarray(x)))
        s_all = np.concatenate([sw.ravel(), sH.ravel()])
        slope = gl * s_all                        # d/dt L(x + t*s*e_i), t > 0 (|.| already linear on the face)
        cand = np.where(~free & (slope < 0))[0]
        cand = cand[np.argsort(slope[cand])][:a.release]
        print(f'round {rnd}: zeros with negative release slope {int((~free & (slope < 0)).sum())}, releasing {len(cand)}'
              f' (min slope {slope[cand].min() if len(cand) else 0:.3e})', flush=True)
        if len(cand) == 0:
            break
        fw = free_w.ravel().copy(); fH = free_H.ravel().copy()
        for i in cand:
            if i < nw: fw[i] = True
            else: fH[i - nw] = True
        free_w = fw.reshape(free_w.shape); free_H = fH.reshape(free_H.shape)
    if best is None:
        print('no feasible point found'); best = (le, x)
    w, H = unpack(best[1])
    np.savez(a.out, w=np.asarray(w), W=np.asarray(H - w.sum(1)))
    print(f'best feasible lambda_eff {best[0]:.12f}; wrote {a.out}', flush=True)


if __name__ == '__main__':
    main()
