"""Shape test: split each group of a continuous R x B x C fit into two groups of B/2 vectors and measure error_2.

Why: in the verifier cost model the inner QROAM costs R*C*ceil((B+1)/16) + 16*b2 Toffolis and 15*b2 temporary qubits
(b2 = ceil(log2 B) + 11), so B = 63 instead of 127 halves the per-column price and frees 17 qubits.  18x63x28 keeps
the vector count of 9x127x45 (1,134 vs 1,143 rows) and raises the rank to 504; the only new constraint is block
structure (cross terms between the two halves of a group are lost).

Steps: drop the weakest vector of each group (smallest M_ii, M = W W^T), bisect the rest so the lost cross coupling
S_ij = M_ij^2 (1 + K_ij^2) (K = (u u^T)^2, the pair-space Gram) is small, start each half from the top-C eigenpairs
of its block of M, then exact weight sweeps (scratch/chem_fit/als.py) and, optionally, joint Adam / L-BFGS on U and w
(scratch/chem_fit/fitlib.py, GPU f32) with exact f64 error checks.

    python split.py SRC.npz OUT_PREFIX [--C 28] [--method spectral|random] [--als 4] [--adam 0] [--lbfgs 0]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CHEM_FIT = Path(__file__).resolve().parents[2] / 'chem_fit'
sys.path.insert(0, str(CHEM_FIT))


def cut_weight(S, a):
    """Sum of S over pairs split by the 0/1 assignment a."""
    m = a.astype(bool)
    return float(S[np.ix_(m, ~m)].sum())


def bisect(S, rng, method):
    n = S.shape[0]
    half = n // 2
    if method == 'random':
        a = np.zeros(n, int)
        a[rng.permutation(n)[:half]] = 1
        return a
    d = S.sum(1) + 1e-30
    L = np.eye(n) - S / np.sqrt(np.outer(d, d))
    ev, V = np.linalg.eigh(L)
    f = V[:, 1] / np.sqrt(d)
    a = np.zeros(n, int)
    a[np.argsort(f)[:half]] = 1
    # greedy pair swaps (Kernighan-Lin style) on the cut weight
    best = cut_weight(S, a)
    improved = True
    while improved:
        improved = False
        m = a.astype(bool)
        # gain of moving i to the other side: (links to own side) - (links to other side)
        own = np.where(m, S[:, m].sum(1), S[:, ~m].sum(1))
        oth = np.where(m, S[:, ~m].sum(1), S[:, m].sum(1))
        gain = oth - own                       # positive: moving i reduces the cut
        ia = np.where(m)[0][np.argsort(-gain[m])[:8]]
        ib = np.where(~m)[0][np.argsort(-gain[~m])[:8]]
        for i in ia:
            for j in ib:
                a2 = a.copy(); a2[i], a2[j] = 0, 1
                c = cut_weight(S, a2)
                if c < best - 1e-15:
                    a, best, improved = a2, c, True
                    break
            if improved:
                break
    return a


def split_fit(U, W, C, method, seed=0):
    R, B, N = U.shape
    rng = np.random.default_rng(seed)
    Bh = (B - 1) // 2
    U2, W2, info = [], [], []
    for r in range(R):
        u = U[r] / np.linalg.norm(U[r], axis=1, keepdims=True)
        M = W[r] @ W[r].T
        K = (u @ u.T) ** 2
        keep = np.argsort(np.diag(M))[::-1][:2 * Bh]          # drop the weakest vector(s)
        Mk, Kk = M[np.ix_(keep, keep)], K[np.ix_(keep, keep)]
        S = Mk ** 2 * (1.0 + Kk ** 2)
        np.fill_diagonal(S, 0.0)
        a = bisect(S, rng, method)
        tot = float(S.sum()) / 2
        info.append((r, cut_weight(S, a) / max(tot, 1e-30)))
        for side in (1, 0):
            idx = keep[a == side]
            Ms = M[np.ix_(idx, idx)]
            l, V = np.linalg.eigh(Ms)
            o = np.argsort(l)[::-1][:C]
            U2.append(U[r][idx])
            W2.append(V[:, o] * np.sqrt(np.clip(l[o], 0, None)))
    return np.stack(U2), np.stack(W2), info


def Dw(W):
    return float(0.5 * np.sum(np.sum(np.abs(W), axis=1) ** 2 - np.sum(W, axis=1) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('out', type=Path, help='output prefix (writes PREFIX_als.npz, PREFIX_fit.npz)')
    ap.add_argument('--C', type=int, default=28)
    ap.add_argument('--method', choices=['spectral', 'random'], default='spectral')
    ap.add_argument('--als', type=int, default=4)
    ap.add_argument('--gauge', type=int, default=400, help='sign-gauge rotation iterations per group (0 = off)')
    ap.add_argument('--adam', type=int, default=0)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-lo', type=float, default=1e-6)
    ap.add_argument('--lbfgs', type=int, default=0)
    ap.add_argument('--kappa', type=float, default=1e-5)
    ap.add_argument('--start', type=Path, help='skip the split and start the gradient phase from this npz (U, W)')
    a = ap.parse_args()

    from als import ALS, sign_gauge
    als = ALS()
    t0 = time.time()
    if a.start:
        z = np.load(a.start)
        U2, W2 = z['U'], z['W']
        print(f'start {a.start.name}: shape {W2.shape} error_2 {1e3 * als.error(U2, W2):.3f} mHa  D {Dw(W2):.2f}', flush=True)
    else:
        z = np.load(a.src)
        U, W = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
        print(f'source {a.src.name}: shape {W.shape} error_2 {1e3 * als.error(U, W):.3f} mHa  D {Dw(W):.2f}', flush=True)
        U2, W2, info = split_fit(U, W, a.C, a.method)
        print('lost coupling share per group:', ' '.join(f'{f:.3f}' for _, f in info), flush=True)
        print(f'split -> {W2.shape}: error_2 {1e3 * als.error(U2, W2):.3f} mHa  D {Dw(W2):.2f}  ({time.time() - t0:.0f}s)', flush=True)
        if a.als:
            W2 = als.sweep(U2, W2, sweeps=a.als, verbose=True)
            print(f'after {a.als} ALS sweeps: error_2 {1e3 * als.error(U2, W2):.3f} mHa  D {Dw(W2):.2f}', flush=True)
        if a.gauge:
            W2 = sign_gauge(W2, iters=a.gauge)
            print(f'after sign gauge: error_2 {1e3 * als.error(U2, W2):.3f} mHa  D {Dw(W2):.2f}', flush=True)
        np.savez(f'{a.out}_als.npz', U=U2, W=W2)

    if a.adam or a.lbfgs:
        import jax
        import jax.numpy as jnp
        from fitlib import Problem, make_loss, adam_run, lbfgs_run
        prob = Problem(dtype=jnp.float32)
        f = make_loss(prob, a.kappa)
        params = (jax.device_put(jnp.asarray(U2, jnp.float32), prob.dev), jax.device_put(jnp.asarray(W2, jnp.float32), prob.dev))
        best = [1e9, None]

        def report(done, p, v):
            e, D = prob.exact(*p)
            if e < best[0]:
                best[0], best[1] = e, (np.asarray(p[0], np.float64), np.asarray(p[1], np.float64))
            print(f'  step {done:6d}: error_2 {1e3 * e:.3f} mHa  D {D:.2f}  ({time.time() - t0:.0f}s)', flush=True)
            return None
        if a.adam:
            params = adam_run(f, params, a.adam, a.lr, a.lr_lo, chunk=1000, report=report)
        if a.lbfgs:
            params = lbfgs_run(f, params, a.lbfgs, chunk=500, report=report)
        np.savez(f'{a.out}_fit.npz', U=best[1][0], W=best[1][1])
        print(f'best error_2 {1e3 * best[0]:.3f} mHa -> {a.out}_fit.npz', flush=True)


if __name__ == '__main__':
    main()
