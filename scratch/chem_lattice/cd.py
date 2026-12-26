"""Exact lattice coordinate descent for the DF-THC angle words (clean slate, own fit).

All two-body angles live on the brot grid theta/pi = word / 2^(brot-1) from the start.  A move changes one word
by +-s; it changes one row ph_rb of the pair features, hence A_r (C x P) by w_rb (x) d, and
    dH = g d^T + d g^T + s2 d d^T,   g = A_r^T w_rb,  s2 = |w_rb|^2,
so the exact change of |H|_F^2 needs only H d (one GEMM per row for all candidates).  No quadratic model, no
refit per candidate.  Between sweeps, w (continuous in the verifier) is refit exactly by L-BFGS on |H|^2.

    python cd.py START.npz OUT.npz [--brot 7] [--sweeps 4] [--steps 1 2] [--witers 150]
START: npz with theta (R*B, N-1) = theta/pi on `edges`, W (R,B,C)  (e.g. chem_fit/runs/noise_nu0.npz)
"""
import argparse, time, sys
from pathlib import Path
import numpy as np
from scipy.linalg.blas import dger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'chem_fit'))
from target import load                                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('start'); ap.add_argument('out')
ap.add_argument('--brot', type=int, default=7)
ap.add_argument('--sweeps', type=int, default=4)
ap.add_argument('--steps', type=int, nargs='+', default=[1])
ap.add_argument('--moves', type=int, default=3, help='accepted moves per row visit')
ap.add_argument('--witers', type=int, default=150)
ap.add_argument('--rows', type=int, default=0, help='debug: only this many rows per sweep')
ap.add_argument('--resume', help='npz from a previous run: words and w')
ap.add_argument('--top', type=int, default=12, help='exact dE only for the best TOP by the cheap terms')
ap.add_argument('--target', type=float, default=20.0, help='stop when error_2 (mHa) reaches this')
ap.add_argument('--min-gain', type=float, default=0.02, help='stop when a sweep gains less than this fraction')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--check', type=int, default=200, help='full recompute of H every this many rows')
a = ap.parse_args()

z = load()
T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']
P = T.shape[0]
s = np.load(a.start)
theta, edges, w = np.asarray(s['theta'], np.float64), np.asarray(s['edges'], np.int64), np.array(s['W'], np.float64)
R, B, C = w.shape
NV, NE = theta.shape
N = NE + 1
Q = 2 ** (a.brot - 1)                                      # words per pi
MOD = 2 * Q


def decode(words):                                         # (n, NE) int -> (n, N) unit rows, verifier convention
    th = np.pi * np.asarray(words, np.float64) / Q
    v = np.zeros((th.shape[0], N)); v[:, 0] = 1.0
    co, si = np.cos(th), np.sin(th)
    for k, (p, c) in enumerate(edges):
        pv, cv = v[:, p].copy(), v[:, c]
        v[:, p] = co[:, k] * pv - si[:, k] * cv
        v[:, c] = si[:, k] * pv + co[:, k] * cv
    return v


def feats(u):
    return u[:, ii] * u[:, jj] * sm


def build_A(ph, w):
    phr = ph.reshape(R, B, P)
    return np.stack([w[r].T @ phr[r] for r in range(R)])               # (R, C, P)


def full_H(A):
    A2 = A.reshape(-1, P)
    return A2.T @ A2 - T


def err_mha(H):
    return 1e3 * np.sqrt(np.sum(H * H))


def refit_w(ph, w, iters, mem=12):
    """L-BFGS on f(w) = |A^T A - T|^2, A = einsum(w, ph).  grad_A = 4 A H."""
    phr = ph.reshape(R, B, P)

    def fg(wv):
        A = build_A(phr, wv)
        H = full_H(A)
        GA = (4.0 * (A.reshape(-1, P) @ H)).reshape(R, C, P)
        return float(np.sum(H * H)), np.stack([phr[r] @ GA[r].T for r in range(R)])
    x = w.copy(); f, g = fg(x)
    S, Y = [], []
    for it in range(iters):
        q = g.copy(); al = []
        for sv, yv in reversed(list(zip(S, Y))):
            rho = 1.0 / np.sum(yv * sv); al.append(rho * np.sum(sv * q)); q -= al[-1] * yv
        if S:
            q *= np.sum(S[-1] * Y[-1]) / np.sum(Y[-1] * Y[-1])
        for (sv, yv), alv in zip(zip(S, Y), reversed(al)):
            rho = 1.0 / np.sum(yv * sv); q += sv * (alv - rho * np.sum(yv * q))
        dvec = -q; t = 1.0
        gd = np.sum(g * dvec)
        if gd >= 0:
            dvec = -g; gd = -np.sum(g * g); S, Y = [], []; t = 1e-3 / max(np.sqrt(-gd), 1e-30)
        while True:
            xn = x + t * dvec; fn, gn = fg(xn)
            if fn <= f + 1e-4 * t * gd or t < 1e-12:
                break
            t *= 0.5
        S.append(xn - x); Y.append(gn - g)
        if len(S) > mem:
            S.pop(0); Y.pop(0)
        if f - fn < 1e-14 * f:
            x, f = xn, fn; break
        x, f, g = xn, fn, gn
    return x


t0 = time.time()
cont = decode(theta * Q)                                   # exact continuous reconstruction (non-integer words)
ph_c = feats(cont)
print(f'continuous start: error_2 = {err_mha(full_H(build_A(ph_c, w))):.3f} mHa', flush=True)
words = np.mod(np.rint(theta * Q).astype(np.int64), MOD)
if a.resume:
    rz = np.load(a.resume); words = rz['words'].astype(np.int64); w = rz['w'].astype(np.float64)
ph = feats(decode(words))
A = build_A(ph, w); H = full_H(A)
print(f'nearest rounding, w fixed: {err_mha(H):.3f} mHa  ({time.time()-t0:.0f}s)', flush=True)
w = refit_w(ph, w, 0 if a.resume else a.witers); A = build_A(ph, w); H = full_H(A)
print(f'start (w refit unless resumed): {err_mha(H):.3f} mHa  ({time.time()-t0:.0f}s)', flush=True)

deltas = np.array([d for st in a.steps for d in (st, -st)])
rng = np.random.default_rng(a.seed)
hist = []
for sweep in range(a.sweeps):
    order = rng.permutation(NV)
    if a.rows:
        order = order[:a.rows]
    acc = 0; e0 = err_mha(H); ts = time.time()
    for n, row in enumerate(order):
        r, b = divmod(int(row), B)
        wb = w[r, b]; s2 = float(wb @ wb)
        for _ in range(a.moves):
            g = A[r].T @ wb                                            # (P,)
            Hg = H @ g
            cand = np.repeat(words[row][None], NE * len(deltas), 0)
            idx = np.arange(NE * len(deltas))
            cand[idx, idx // len(deltas)] = np.mod(cand[idx, idx // len(deltas)] + np.tile(deltas, NE), MOD)
            D = feats(decode(cand)) - ph[row]                          # (K, P)
            gd = D @ g; dd = np.einsum('kp,kp->k', D, D); gg = g @ g; dg = D @ Hg
            cheap = 4 * dg + 2 * (gg * dd + gd ** 2) + 4 * s2 * gd * dd + s2 ** 2 * dd ** 2
            top = np.argpartition(cheap, a.top)[:a.top] if len(cheap) > a.top else np.arange(len(cheap))
            Dt = D[top]
            dE = np.full(len(D), np.inf)
            dE[top] = cheap[top] + 2 * s2 * np.einsum('kp,kp->k', Dt @ H, Dt)   # exact for the screened set
            k = int(np.argmin(dE))
            if dE[k] >= 0:
                break
            d = D[k]
            uvec = g + 0.5 * s2 * d                                    # dH = u d^T + d u^T, in place
            Ht = H.T                                                   # F-contiguous view of C-ordered H
            dger(1.0, d, uvec, a=Ht, overwrite_a=1); dger(1.0, uvec, d, a=Ht, overwrite_a=1)
            A[r] += np.outer(wb, d)
            ph[row] += d; words[row] = cand[k]; acc += 1
        if a.check and (n + 1) % a.check == 0:
            ph[:] = feats(decode(words)); A = build_A(ph, w); Hf = full_H(A)
            drift = err_mha(Hf - H); H = Hf
            print(f'  sweep {sweep} row {n+1}/{len(order)}: {err_mha(H):.3f} mHa, accepted {acc}, drift {drift:.2e}, '
                  f'{(time.time()-ts)/(n+1)*1e3:.0f} ms/row', flush=True)
    ph[:] = feats(decode(words)); A = build_A(ph, w); H = full_H(A); e1 = err_mha(H)
    w = refit_w(ph, w, a.witers); A = build_A(ph, w); H = full_H(A); e2 = err_mha(H)
    hist.append((sweep, e0, e1, e2, acc))
    print(f'SWEEP {sweep}: {e0:.3f} -> CD {e1:.3f} -> w refit {e2:.3f} mHa, accepted {acc}, '
          f'{time.time()-ts:.0f}s', flush=True)
    np.savez(a.out, words=words, w=w, tree_edges=edges, brot=a.brot, error_2=e2, hist=np.array(hist))
    if e2 <= a.target:
        print(f'STOP: target {a.target} mHa reached'); break
    if (e0 - e2) / e0 < a.min_gain:
        print(f'STOP: sweep gain {(e0-e2)/e0:.3%} < {a.min_gain:.0%}'); break
print('done', time.time() - t0)
