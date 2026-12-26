"""Local test of the 18x63 shape: can two 63-vector groups (Cn columns each) reproduce one public group's contribution?

Target G = A_r^T A_r of group r of a 9x127x45 fit (P x P, rank 45).  Model A' = [W_1^T Phi_1; W_2^T Phi_2].
Gram form (no P x P arrays):  ||A'^T A' - G||^2 = ||A' A'^T||^2 - 2 ||A_r A'^T||^2 + ||A_r A_r^T||^2.
Reported as an absolute Frobenius error in mHa (the same units as error_2).  Start: spectral halves of the group's own
vectors (split.py) with top-Cn eigenpairs of each block of M = W W^T, then Adam and L-BFGS (JAX, float64, CPU).

    python distill.py FIT.npz [--groups 0,8] [--Cn 28] [--adam 20000] [--lbfgs 5000]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'chem_fit'))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fit', type=Path)
    ap.add_argument('--groups', default='0,8')
    ap.add_argument('--Cn', type=int, default=28)
    ap.add_argument('--adam', type=int, default=20000)
    ap.add_argument('--lbfgs', type=int, default=5000)
    ap.add_argument('--lr', type=float, default=3e-3)
    a = ap.parse_args()

    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    import optax
    from split import split_fit
    from target import load

    z = load()
    I = jnp.asarray(z['i']); J = jnp.asarray(z['j']); sm = jnp.asarray(z['sm'])
    f = np.load(a.fit)
    U, W = np.asarray(f['U'], np.float64), np.asarray(f['W'], np.float64)
    U = U / np.linalg.norm(U, axis=2, keepdims=True)

    def amat(Ug, Wg):                                   # (G, B, N), (G, B, C) -> (G*C, P)
        u = Ug / jnp.linalg.norm(Ug, axis=2, keepdims=True)
        ph = sm * (u[:, :, I] * u[:, :, J])
        return jnp.einsum('gbc,gbp->gcp', Wg, ph).reshape(-1, ph.shape[-1])

    for r in [int(x) for x in a.groups.split(',')]:
        t0 = time.time()
        Ar = amat(jnp.asarray(U[r:r + 1]), jnp.asarray(W[r:r + 1]))          # (45, P)
        G2 = float(jnp.sum((Ar @ Ar.T) ** 2))
        U2, W2, _ = split_fit(U[r:r + 1], W[r:r + 1], a.Cn, 'spectral')

        def loss(p):
            A2 = amat(*p)
            return jnp.sum((A2 @ A2.T) ** 2) - 2.0 * jnp.sum((Ar @ A2.T) ** 2) + G2

        err = lambda p: 1e3 * float(np.sqrt(max(float(loss(p)), 0.0)))
        p = (jnp.asarray(U2), jnp.asarray(W2))
        print(f'group {r}: |G| {1e3 * np.sqrt(G2):.1f} mHa;  split start {err(p):.3f} mHa', flush=True)
        sched = optax.cosine_decay_schedule(a.lr, a.adam, alpha=1e-3)
        opt = optax.adam(sched)
        s = opt.init(p)
        vg = jax.jit(jax.value_and_grad(lambda q: 1e4 * loss(q)))

        @jax.jit
        def chunk(p, s):
            def body(_, c):
                p, s = c
                _, g = vg(p)
                upd, s = opt.update(g, s, p)
                return optax.apply_updates(p, upd), s
            return jax.lax.fori_loop(0, 1000, body, (p, s))
        for k in range(0, a.adam, 1000):
            p, s = chunk(p, s)
            if (k // 1000) % 5 == 4:
                print(f'  adam {k + 1000:6d}: {err(p):.4f} mHa  ({time.time() - t0:.0f}s)', flush=True)
        if a.lbfgs:
            lo = optax.lbfgs(memory_size=30)
            fl = lambda q: 1e4 * loss(q)
            vgl = optax.value_and_grad_from_state(fl)
            ls = lo.init(p)

            @jax.jit
            def lchunk(p, ls):
                def body(_, c):
                    p, ls = c
                    v, g = vgl(p, state=ls)
                    upd, ls = lo.update(g, ls, p, value=v, grad=g, value_fn=fl)
                    return optax.apply_updates(p, upd), ls
                return jax.lax.fori_loop(0, 500, body, (p, ls))
            for k in range(0, a.lbfgs, 500):
                p, ls = lchunk(p, ls)
            print(f'  lbfgs {a.lbfgs}: {err(p):.4f} mHa  ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
