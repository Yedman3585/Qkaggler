"""Continuation split: 9 x 127 x C0 -> 18 x 63 x Cn without the abrupt jump of split.py.

Each group gets a vector partition V1 | V2 (63 + 63, the weakest vector dropped) and a column partition S1 | S2
(Cn each; the C0 original columns are rotated so that the first ones live mostly on V1 and the others on V2, and
2*Cn - C0 zero columns are added).  The loss is
    error_2^2 + kappa * D(w) + mu(t) * sum(mask * w^2),
with mask = 1 on the cross blocks (V1 x S2, V2 x S1) and on the dropped vector; mu grows geometrically over the fade.
After the fade the cross blocks are ~0 and the fit is cut into 18 groups exactly, then refined at the new shape.

    python fade_split.py SRC.npz OUT_PREFIX [--Cn 28] [--fade 30000] [--after 30000]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CHEM_FIT = Path(__file__).resolve().parents[2] / 'chem_fit'
sys.path.insert(0, str(CHEM_FIT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from split import bisect  # noqa: E402


def plan(U, W, Cn, seed=0):
    """Vector halves, rotated columns and masks for every group."""
    R, B, C0 = W.shape
    rng = np.random.default_rng(seed)
    Bh = (B - 1) // 2
    W2 = np.zeros((R, B, 2 * Cn))
    mask = np.zeros((R, B, 2 * Cn))
    halves = []
    for r in range(R):
        u = U[r] / np.linalg.norm(U[r], axis=1, keepdims=True)
        M = W[r] @ W[r].T
        K = (u @ u.T) ** 2
        keep = np.argsort(np.diag(M))[::-1][:2 * Bh]
        drop = np.setdiff1d(np.arange(B), keep)
        S = M[np.ix_(keep, keep)] ** 2 * (1.0 + K[np.ix_(keep, keep)] ** 2)
        np.fill_diagonal(S, 0.0)
        a = bisect(S, rng, 'spectral')
        V1, V2 = keep[a == 1], keep[a == 0]
        # rotate columns: eigenvectors of W_V1^T W_V1 - W_V2^T W_V2 (largest first -> S1)
        D = W[r][V1].T @ W[r][V1] - W[r][V2].T @ W[r][V2]
        ev, O = np.linalg.eigh(D)
        O = O[:, ::-1]
        Wr = W[r] @ O
        n1 = min(Cn, int(np.sum(ev > 0)))
        n1 = max(n1, C0 - Cn)
        cols1, cols2 = np.arange(n1), np.arange(n1, C0)
        W2[r][:, :n1] = Wr[:, cols1]
        W2[r][:, Cn:Cn + len(cols2)] = Wr[:, cols2]
        mask[r][np.ix_(V2, np.arange(Cn))] = 1.0
        mask[r][np.ix_(V1, np.arange(Cn, 2 * Cn))] = 1.0
        mask[r][drop, :] = 1.0
        # sign gauge per column (free): make column sums positive
        sgn = np.sign(W2[r].sum(0) + 1e-30)
        W2[r] *= sgn
        halves.append((V1, V2))
    return W2, mask, halves


def cut(U, W, halves, Cn):
    U2, W2 = [], []
    for r, (V1, V2) in enumerate(halves):
        U2 += [U[r][V1], U[r][V2]]
        W2 += [W[r][V1][:, :Cn], W[r][V2][:, Cn:]]
    return np.stack(U2), np.stack(W2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--Cn', type=int, default=28)
    ap.add_argument('--fade', type=int, default=30000)
    ap.add_argument('--mu0', type=float, default=1e-6)
    ap.add_argument('--mu1', type=float, default=1e-1)
    ap.add_argument('--after', type=int, default=30000)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--kappa', type=float, default=1e-5)
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import optax
    from fitlib import Problem, make_loss, adam_run
    from als import ALS

    z = np.load(a.src)
    U, W = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
    als = ALS()
    t0 = time.time()
    W2, mask, halves = plan(U, W, a.Cn)
    print(f'source error_2 {1e3 * als.error(U, W):.3f}; planned 9x127x{2 * a.Cn}: error_2 {1e3 * als.error(U, W2):.3f} mHa, '
          f'masked weight share {np.sum(mask * W2 ** 2) / np.sum(W2 ** 2):.4f}', flush=True)
    Uc, Wc = cut(U, W2 * (1 - mask), halves, a.Cn)
    print(f'  (cutting right away would give {1e3 * als.error(Uc, Wc):.3f} mHa)', flush=True)

    prob = Problem(dtype=jnp.float32)
    dev = prob.dev
    m = jax.device_put(jnp.asarray(mask, jnp.float32), dev)
    scale = 1e4
    steps = a.fade
    mus = jnp.asarray(np.geomspace(a.mu0, a.mu1, steps), jnp.float32)
    opt = optax.adam(optax.cosine_decay_schedule(a.lr, steps, alpha=0.1))

    def loss(p, mu):
        Up, Wp = p
        return scale * (prob.err2sq(Up, Wp) + a.kappa * prob.Dw(Wp) + mu * jnp.sum(m * Wp * Wp))

    vg = jax.value_and_grad(loss)

    @jax.jit
    def run(p, s, k0):
        def body(i, c):
            p, s = c
            _, g = vg(p, mus[k0 + i])
            upd, s = opt.update(g, s, p)
            return optax.apply_updates(p, upd), s
        return jax.lax.fori_loop(0, 1000, body, (p, s))

    p = (jax.device_put(jnp.asarray(U, jnp.float32), dev), jax.device_put(jnp.asarray(W2, jnp.float32), dev))
    s = opt.init(p)
    for k0 in range(0, steps, 1000):
        p, s = run(p, s, k0)
        if (k0 // 1000) % 3 == 2 or k0 + 1000 >= steps:
            Un, Wn = np.asarray(p[0], np.float64), np.asarray(p[1], np.float64)
            e = als.error(Un, Wn)
            share = np.sum(mask * Wn ** 2) / np.sum(Wn ** 2)
            Uc, Wc = cut(Un, Wn * (1 - mask), halves, a.Cn)
            print(f'  fade {k0 + 1000:6d}: mu {float(mus[min(k0 + 999, steps - 1)]):.1e}  error_2 {1e3 * e:.3f}  masked share {share:.2e}  '
                  f'cut -> {1e3 * als.error(Uc, Wc):.3f} mHa  ({time.time() - t0:.0f}s)', flush=True)
    Un, Wn = np.asarray(p[0], np.float64), np.asarray(p[1], np.float64)
    Uc, Wc = cut(Un, Wn * (1 - mask), halves, a.Cn)
    np.savez(f'{a.out}_cut.npz', U=Uc, W=Wc)
    print(f'cut 18x63x{a.Cn}: error_2 {1e3 * als.error(Uc, Wc):.3f} mHa', flush=True)
    if a.after:
        f = make_loss(prob, a.kappa)
        best = [1e9, None]

        def report(done, pp, v):
            e, D = prob.exact(*pp)
            if e < best[0]:
                best[0], best[1] = e, (np.asarray(pp[0], np.float64), np.asarray(pp[1], np.float64))
            if (done // 1000) % 5 == 0:
                print(f'  after {done:6d}: error_2 {1e3 * e:.3f} mHa  D {D:.2f}  ({time.time() - t0:.0f}s)', flush=True)
        pc = (jax.device_put(jnp.asarray(Uc, jnp.float32), dev), jax.device_put(jnp.asarray(Wc, jnp.float32), dev))
        adam_run(f, pc, a.after, a.lr, 1e-6, chunk=1000, report=report)
        np.savez(f'{a.out}_fit.npz', U=best[1][0], W=best[1][1])
        print(f'best error_2 {1e3 * best[0]:.3f} mHa -> {a.out}_fit.npz', flush=True)


if __name__ == '__main__':
    main()
