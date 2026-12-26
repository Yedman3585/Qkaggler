"""GPU exact lattice coordinate descent for the DF-THC two-body angle words (own fit, clean slate).

Same objective and move algebra as scratch/chem_lattice/cd.py, but every candidate of a row visit is scored
exactly on the GPU in one batch (no screening), and a whole row visit (up to --moves accepted moves) runs inside
one jitted while-loop.  float32 on the GPU; H is rebuilt from scratch every --rebuild rows, and the error reported
at the end of a sweep is recomputed in float64 on the CPU.

Packed features (chem_fit/target.py): ph[row, p] = sm_p * u[i_p] * u[j_p];  A_r = w_r^T ph_r (C x P);
H = sum_r A_r^T A_r - T';  error_2 = |H|_F.  A move ph_row -> ph_row + d (row = (r, b)) gives
    dE = 4 d.Hg + 2 s2 d.Hd + 2 |g|^2 |d|^2 + 2 (g.d)^2 + 4 s2 (g.d) |d|^2 + s2^2 |d|^4,
    g = A_r^T w_rb,  s2 = |w_rb|^2.

Run (WSL):
  PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
  $PY gcd.py START.npz OUT.npz [--resume NPZ] [--sweeps 50] [--moves 30] [--steps 1 2] [--witers 300]
START: npz with theta (R*B, N-1) (= theta/pi on `edges`), edges, W (R,B,C)    (chem_fit run format)
--resume: npz with words, w (chem_lattice / gcd output)
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'chem_fit'))
from target import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('start'); ap.add_argument('out')
ap.add_argument('--resume')
ap.add_argument('--brot', type=int, default=7)
ap.add_argument('--sweeps', type=int, default=50)
ap.add_argument('--moves', type=int, default=30, help='max accepted moves per row visit')
ap.add_argument('--steps', type=int, nargs='+', default=[1, 2])
ap.add_argument('--witers', type=int, default=300, help='L-BFGS iterations on w after each sweep')
ap.add_argument('--rebuild', type=int, default=64, help='rebuild H from A every this many rows')
ap.add_argument('--target', type=float, default=19.5)
ap.add_argument('--min-gain', type=float, default=0.003, help='stop when a sweep gains less than this fraction')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--rows', type=int, default=0, help='debug: rows per sweep')
a = ap.parse_args()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

f32 = jnp.float32
z = load()
T64 = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']
P = T64.shape[0]
s = np.load(a.start)
edges = np.asarray(s['edges'], np.int64)
w = np.array(s['W'], np.float64)
R, B, C = w.shape
NE = edges.shape[0]; N = NE + 1
Q = 2 ** (a.brot - 1); MOD = 2 * Q
if a.resume:
    rz = np.load(a.resume)
    words = rz['words'].astype(np.int32); w = rz['w'].astype(np.float64)
else:
    words = np.mod(np.rint(np.asarray(s['theta'], np.float64) * Q).astype(np.int64), MOD).astype(np.int32)
NV = words.shape[0]
assert NV == R * B, (NV, R, B)

EP = jnp.asarray(edges[:, 0]); EC = jnp.asarray(edges[:, 1])
II = jnp.asarray(ii); JJ = jnp.asarray(jj); SM = jnp.asarray(sm, f32)
T = jnp.asarray(T64, f32)
deltas = np.array([d for st in a.steps for d in (st, -st)], np.int32)
ND = len(deltas)
K = NE * ND
CAND_K = jnp.asarray(np.repeat(np.arange(NE), ND))           # which word each candidate changes
CAND_D = jnp.asarray(np.tile(deltas, NE))


def decode(wd):
    """(n, NE) int words -> (n, N) unit vectors, verifier convention (Givens on edges, from e_0)."""
    th = (jnp.pi / Q) * wd.astype(f32)
    co, si = jnp.cos(th), jnp.sin(th)
    v = jnp.zeros((wd.shape[0], N), f32).at[:, 0].set(1.0)

    def step(v, k):
        p, c = EP[k], EC[k]
        pv, cv = v[:, p], v[:, c]
        v = v.at[:, p].set(co[:, k] * pv - si[:, k] * cv)
        v = v.at[:, c].set(si[:, k] * pv + co[:, k] * cv)
        return v, None
    v, _ = jax.lax.scan(step, v, jnp.arange(NE))
    return v


def feats(u):
    return u[:, II] * u[:, JJ] * SM


@jax.jit
def build_A(ph, w):
    return jnp.einsum('rbc,rbp->rcp', w, ph.reshape(R, B, P))


@jax.jit
def build_H(A):
    A2 = A.reshape(-1, P)
    return A2.T @ A2 - T


def visit_row(H, Ar, ph_row, wrow, wb, maxmoves):
    """Up to maxmoves best-improvement moves on one row. Returns updated (H, Ar, ph_row, wrow, n_acc, gain)."""
    s2 = jnp.dot(wb, wb)

    def cond(st):
        return jnp.logical_and(st[4] < maxmoves, st[6])

    def body(st):
        H, Ar, ph_row, wrow, n, gain, _ = st
        g = Ar.T @ wb
        Hg = H @ g
        cw = jnp.broadcast_to(wrow, (K, NE))
        cw = cw.at[jnp.arange(K), CAND_K].set(jnp.mod(wrow[CAND_K] + CAND_D, MOD))
        D = feats(decode(cw)) - ph_row[None, :]
        dHd = jnp.sum((D @ H) * D, axis=1)
        gd = D @ g; dd = jnp.sum(D * D, axis=1); gg = jnp.dot(g, g); dg = D @ Hg
        dE = 4 * dg + 2 * s2 * dHd + 2 * gg * dd + 2 * gd ** 2 + 4 * s2 * gd * dd + s2 ** 2 * dd ** 2
        k = jnp.argmin(dE)
        ok = dE[k] < 0
        d = jnp.where(ok, D[k], 0.0)
        u = g + 0.5 * s2 * d
        H = H + jnp.outer(d, u) + jnp.outer(u, d)
        Ar = Ar + jnp.outer(wb, d)
        ph_row = ph_row + d
        wrow = jnp.where(ok, cw[k], wrow)
        return (H, Ar, ph_row, wrow, n + ok.astype(jnp.int32), gain + jnp.where(ok, -dE[k], 0.0), ok)
    st = (H, Ar, ph_row, wrow, jnp.int32(0), f32(0.0), jnp.bool_(True))
    st = jax.lax.while_loop(cond, body, st)
    return st[:6]


visit_row = jax.jit(visit_row, static_argnums=(5,), donate_argnums=(0,))


def loss_w(wv, ph):
    H = build_H(build_A(ph, wv))
    return jnp.sum(H * H)


_OPT = optax.lbfgs()


@jax.jit
def _lbfgs_step(x, st, ph):
    fun = lambda y: loss_w(y, ph)  # noqa: E731
    val, grad = optax.value_and_grad_from_state(fun)(x, state=st)
    upd, st = _OPT.update(grad, st, x, value=val, grad=grad, value_fn=fun)
    return optax.apply_updates(x, upd), st, val


def refit_w(ph, wv, iters):
    st = _OPT.init(wv)
    x = wv
    for _ in range(iters):
        x, st, val = _lbfgs_step(x, st, ph)
    return x


def err64(words_np, w_np):
    """float64 CPU error_2 in mHa (packed form, equals the verifier's error_2)."""
    th = np.pi * words_np.astype(np.float64) / Q
    v = np.zeros((NV, N)); v[:, 0] = 1.0
    co, si = np.cos(th), np.sin(th)
    for k, (p, c) in enumerate(edges):
        pv, cv = v[:, p].copy(), v[:, c].copy()
        v[:, p] = co[:, k] * pv - si[:, k] * cv
        v[:, c] = si[:, k] * pv + co[:, k] * cv
    ph = (v[:, ii] * v[:, jj] * sm).reshape(R, B, P)
    A = np.einsum('rbc,rbp->rcp', w_np, ph).reshape(-1, P)
    H = A.T @ A - T64
    return 1e3 * np.sqrt(np.sum(H * H))


t0 = time.time()
words_j = jnp.asarray(words)
w_j = jnp.asarray(w, f32)
ph = feats(decode(words_j))
A = build_A(ph, w_j); H = build_H(A)
print(f'{R}x{B}x{C}, {NV} rows x {NE} words, {K} candidates per move; start error_2 '
      f'{1e3*float(jnp.sqrt(jnp.sum(H*H))):.3f} mHa (f32), {err64(words, w):.3f} (f64)  [{time.time()-t0:.0f}s]',
      flush=True)
if not a.resume:
    w_j = refit_w(ph, w_j, a.witers); A = build_A(ph, w_j); H = build_H(A)
    print(f'w refit: {1e3*float(jnp.sqrt(jnp.sum(H*H))):.3f} mHa', flush=True)

rng = np.random.default_rng(a.seed)
hist = []
best = None
for sweep in range(a.sweeps):
    order = rng.permutation(NV)
    if a.rows:
        order = order[:a.rows]
    ts = time.time(); acc = 0
    e0 = 1e3 * float(jnp.sqrt(jnp.sum(H * H)))
    for n, row in enumerate(order):
        r, b = divmod(int(row), B)
        H, Ar, ph_row, wrow, nacc, gain = visit_row(H, A[r], ph[row], words_j[row], w_j[r, b], a.moves)
        A = A.at[r].set(Ar); ph = ph.at[row].set(ph_row); words_j = words_j.at[row].set(wrow)
        acc += int(nacc)
        if (n + 1) % a.rebuild == 0:
            ph_exact = feats(decode(words_j[jnp.asarray(order[n + 1 - a.rebuild:n + 1])]))
            ph = ph.at[jnp.asarray(order[n + 1 - a.rebuild:n + 1])].set(ph_exact)
            A = build_A(ph, w_j); H = build_H(A)
    ph = feats(decode(words_j)); A = build_A(ph, w_j); H = build_H(A)
    e1 = 1e3 * float(jnp.sqrt(jnp.sum(H * H)))
    tcd = time.time() - ts
    w_j = refit_w(ph, w_j, a.witers); A = build_A(ph, w_j); H = build_H(A)
    e2 = 1e3 * float(jnp.sqrt(jnp.sum(H * H)))
    words_np = np.asarray(words_j); w_np = np.asarray(w_j, np.float64)
    e64 = err64(words_np, w_np)
    hist.append((sweep, e0, e1, e2, e64, acc))
    print(f'SWEEP {sweep}: {e0:.3f} -> CD {e1:.3f} -> w {e2:.3f} mHa (f64 {e64:.3f}), accepted {acc}, '
          f'CD {tcd:.0f}s, total {time.time()-ts:.0f}s', flush=True)
    np.savez(a.out, words=words_np, w=w_np, tree_edges=edges, brot=a.brot, error_2=e64, hist=np.array(hist))
    if e64 <= a.target:
        print(f'STOP: target {a.target} mHa reached'); break
    if sweep > 0 and (e0 - e2) / e0 < a.min_gain:
        print(f'STOP: sweep gain {(e0-e2)/e0:.3%} < {a.min_gain:.1%}'); break
print(f'done in {time.time()-t0:.0f}s')
