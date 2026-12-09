"""Annealed soft rounding of a DF-THC structure's two-body Givens angles to brot-bit words.

Instead of freezing angles in stages (quantize.py), every angle feels a periodic pull towards the
brot-bit grid whose weight mu grows geometrically from --mu0 to --mu1 over --steps Adam steps:

    loss = epsilon_fro(theta, w) + kappa * D(w) + mu(t) * sum sin^2(pi * scale * theta) / pi^2

(sin^2(pi*scale*theta)/pi^2 ~ squared distance to the nearest grid point, in grid units). While mu
is small the angles still follow the fit and can cross grid cells; at the end the pull dominates
and every angle sits next to its grid point. The angles are then rounded exactly and only w is
refit (--final steps). Same objective and decode as quantize.py.

    python optimizer/softround.py STRUCTURE.npz OUT.npz [--brot 7] [--steps 30000] [--mu0 1e-9 --mu1 1e-3]

OUT.npz holds `words` (R*B, N-1, signed gauge, integers), `theta` (the rounded angles / pi),
`U` (decoded vectors), `W` (R, B, C) and the trace of error_2.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FCIDUMP, SHIFTS, UPPER_ENERGY  # noqa: E402  (puts the starter kit on sys.path)
import encode  # noqa: E402
from encode import signed_angles  # noqa: E402
from quantize import decode  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from dfthc import df_thc_sga  # noqa: E402
from dfthc.train_df_thc_sga import Initialize  # noqa: E402

jax.config.update('jax_default_matmul_precision', 'highest')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('structure', type=Path, help='npz with U (R, B, N) and W (R, B, C)')
    ap.add_argument('out', type=Path)
    ap.add_argument('--brot', type=int, default=7)
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--final', type=int, default=6000, help='Adam steps on w alone after the exact rounding')
    ap.add_argument('--mu0', type=float, default=1e-9)
    ap.add_argument('--mu1', type=float, default=1e-3)
    ap.add_argument('--lr-theta', type=float, default=2e-4)
    ap.add_argument('--lr-w', type=float, default=2e-4)
    ap.add_argument('--lr-final', type=float, default=1e-5)
    ap.add_argument('--kappa', type=float, default=1e-4)
    ap.add_argument('--copies', type=int, help='keep only the C strongest copies of each group (by ||X_rc||_F)')
    ap.add_argument('--tree', type=Path, help='npz whose tree_edges to use (default: the structure\'s own, '
                    'else the log-depth tree). The words are only exact in the tree of the table they came from')
    ap.add_argument('--print-every', type=int, default=1000)
    a = ap.parse_args()

    ref = Initialize(str(FCIDUMP), UPPER_ENERGY)
    with np.load(SHIFTS) as z:
        frozen_shift = {k: jnp.asarray(z[k], dtype=df_thc_sga.dtype) for k in ('Hsym_lower', 'H1_I')}
    with np.load(a.structure) as z:
        U, w0 = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
        own_tree = np.asarray(z['tree_edges']) if 'tree_edges' in z.files else None
    R, B, N = U.shape
    if a.copies and a.copies < w0.shape[2]:
        u = U / np.linalg.norm(U, axis=2, keepdims=True)
        G = np.einsum('rbp,rcp->rbc', u, u) ** 2
        xn = np.einsum('rbc,rbd,rdc->rc', w0, G, w0)
        order = np.argsort(-xn, axis=1)[:, :a.copies]
        w0 = np.take_along_axis(w0, order[:, None, :], axis=2)
    C = w0.shape[2]
    if a.tree is not None:
        with np.load(a.tree) as z:
            edges = np.asarray(z['tree_edges']).astype(np.int64)
    elif own_tree is not None:
        edges = own_tree.astype(np.int64)
    else:
        edges = encode.log_depth_tree(N)
    print('tree:', 'from ' + str(a.tree) if a.tree else ('own' if own_tree is not None else 'log-depth'),
          'edges', edges.shape, flush=True)
    scale = float(1 << (a.brot - 1))
    f32 = lambda x: jnp.asarray(x, dtype=df_thc_sga.dtype)  # noqa: E731

    theta0 = signed_angles(U.reshape(-1, N), edges)
    m = np.where(np.asarray(ref['tril'][0]) == np.asarray(ref['tril'][1]), 1.0, 2.0)
    sqrt_mm = f32(np.sqrt(np.outer(m, m)))

    def residual(theta, w):
        u = decode(theta, edges, N).reshape(R, B, N)
        H2_sqrt = df_thc_sga.Compute_H2_sqrt(u, w)
        return sqrt_mm * df_thc_sga.Compute_H2_residual_after_symmetry_shift(frozen_shift, ref, H2_sqrt)

    def d_penalty(w):
        return 0.5 * jnp.sum(jnp.sum(jnp.abs(w), axis=1) ** 2 - jnp.sum(w, axis=1) ** 2)

    def eps_of(theta, w):
        return jnp.sqrt(jnp.sum(residual(theta, w) ** 2))

    def pull(theta):
        return jnp.sum(jnp.sin(jnp.pi * scale * theta) ** 2) / jnp.pi ** 2

    def loss(p, mu):
        e = eps_of(p['theta'], p['w'])
        return e + a.kappa * d_penalty(p['w']) + mu * pull(p['theta']), e

    opt = optax.multi_transform({'theta': optax.adam(a.lr_theta), 'w': optax.adam(a.lr_w)},
                                {'theta': 'theta', 'w': 'w'})

    @jax.jit
    def step(p, s, mu):
        (l, e), g = jax.value_and_grad(loss, has_aux=True)(p, mu)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, e

    p = {'theta': f32(theta0), 'w': f32(w0)}
    s = opt.init(p)
    e0 = float(eps_of(p['theta'], p['w']))
    th_r = jnp.round(p['theta'] * scale) / scale
    print(f'start: R={R} B={B} C={C} brot={a.brot}  error_2 {1e3 * e0:.3f} mHa; nearest rounding '
          f'{1e3 * float(eps_of(th_r, p["w"])):.3f} mHa (w not refit)', flush=True)
    trace = []
    t0 = time.time()
    ratio = (a.mu1 / a.mu0) ** (1.0 / max(1, a.steps - 1))
    for t in range(a.steps):
        mu = a.mu0 * ratio ** t
        p, s, e = step(p, s, f32(mu))
        if (t + 1) % a.print_every == 0 or t == a.steps - 1:
            d = np.asarray(p['theta']) * scale
            off = np.abs(d - np.round(d))
            th_r = jnp.round(p['theta'] * scale) / scale
            er = float(eps_of(th_r, p['w']))
            trace.append((t + 1, mu, float(e), er, float(off.mean()), float(off.max())))
            print(f'step {t + 1:6d} mu {mu:9.2e}  error_2 {1e3 * float(e):8.3f}  rounded {1e3 * er:8.3f} mHa  '
                  f'offset mean {off.mean():.3f} max {off.max():.3f}  D {float(d_penalty(p["w"])):7.3f}  '
                  f'({time.time() - t0:.0f} s)', flush=True)

    # Exact rounding, then w alone.
    theta_r = jnp.round(p['theta'] * scale) / scale
    wopt = optax.adam(optax.cosine_decay_schedule(a.lr_w, a.final, a.lr_final / a.lr_w))

    @jax.jit
    def wstep(w, s):
        (l, e), g = jax.value_and_grad(
            lambda ww: (eps_of(theta_r, ww) + a.kappa * d_penalty(ww), eps_of(theta_r, ww)), has_aux=True)(w)
        upd, s = wopt.update(g, s, w)
        return optax.apply_updates(w, upd), s, e

    w = p['w']
    ws = wopt.init(w)
    for t in range(a.final):
        w, ws, e = wstep(w, ws)
        if (t + 1) % a.print_every == 0 or t == a.final - 1:
            print(f'w refit {t + 1:6d}  error_2 {1e3 * float(e):8.3f} mHa  D {float(d_penalty(w)):7.3f}', flush=True)
    ef = float(eps_of(theta_r, w))
    words = np.round(np.asarray(theta_r) * scale).astype(np.int64)
    u = np.asarray(decode(theta_r, edges, N)).reshape(R, B, N)
    np.savez(a.out, words=words, theta=np.asarray(theta_r), U=u, W=np.asarray(w), brot=a.brot, tree_edges=edges,
             trace=np.array(trace), error_2=ef)
    print(f'RESULT error_2 {1e3 * ef:.4f} mHa  D {float(d_penalty(w)):.4f}  saved {a.out}', flush=True)


if __name__ == '__main__':
    main()
