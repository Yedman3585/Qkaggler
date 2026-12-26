"""Rounding-noise-aware fit in Givens-angle space (log-depth tree, verifier convention).

loss = 1e4 * |H(decode(theta + nu * h * xi), w)|^2,  xi ~ U(-1, 1) fresh each step,  h = half a brot-bit step,
w kept on fixed column signs (D = 0). E over xi ~ clean loss + (nu h)^2 / 3 * tr(GN curvature in theta), so nu > 0
trades continuous accuracy for a minimum that is flat along the angle lattice.

    python noisefit.py START.npz OUT.npz --nu 1.0 --steps 20000 [--brot 7]
Reports clean error_2 and error_2 after nearest rounding of every angle with w fixed.
"""
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('start'); ap.add_argument('out')
ap.add_argument('--nu', type=float, default=1.0)
ap.add_argument('--steps', type=int, default=20000)
ap.add_argument('--lr', type=float, default=5e-4)
ap.add_argument('--brot', type=int, default=7)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
import jax, jax.numpy as jnp, optax
from fitlib import Problem
N = 76


def log_depth_tree(n=N):
    edges, level, depth = [], [0], 0
    while len(edges) < n - 1:
        nxt = []
        for label in level:
            nxt.append(label)
            right = label + (1 << depth)
            if right < n:
                edges.append((label, right)); nxt.append(right)
        level, depth = nxt, depth + 1
    return np.asarray(edges, dtype=np.int64)


def signed_angles(vectors, edges):
    x = np.array(vectors, dtype=np.float64); x /= np.linalg.norm(x, axis=1, keepdims=True)
    th = np.zeros((len(x), len(edges)))
    for t in range(len(edges) - 1, -1, -1):
        p, q = edges[t]
        s = np.where(x[:, p] > 0, 1.0, np.where(x[:, p] < 0, -1.0, np.where(x[:, q] > 0, -1.0, 1.0)))
        th[:, t] = np.arctan2(s * x[:, q], s * x[:, p])
        x[:, p] = s * np.hypot(x[:, p], x[:, q]); x[:, q] = 0.0
    return th / np.pi


def levels(edges):
    runs, cur, used = [], [], set()
    for t, (p, q) in enumerate(edges):
        if p in used or q in used:
            runs.append(np.array(cur)); cur, used = [], set()
        cur.append(t); used.update((int(p), int(q)))
    return runs + [np.array(cur)]


EDGES = log_depth_tree(); LEV = levels(EDGES)


def decode(theta):
    c, s = jnp.cos(jnp.pi * theta), jnp.sin(jnp.pi * theta)
    u = jnp.zeros((theta.shape[0], N), theta.dtype).at[:, 0].set(1.0)
    for ts in LEV:
        p, q = EDGES[ts, 0], EDGES[ts, 1]
        up, uq = u[:, p], u[:, q]
        u = u.at[:, p].set(c[:, ts] * up - s[:, ts] * uq).at[:, q].set(s[:, ts] * up + c[:, ts] * uq)
    return u


prob = Problem(jnp.float32)
z = np.load(a.start)
U0, W0 = z['U'], z['W']
R, B, C = W0.shape
th0 = signed_angles(U0.reshape(-1, N), EDGES)
back = np.asarray(decode(jnp.asarray(th0)))
un = U0.reshape(-1, N) / np.linalg.norm(U0.reshape(-1, N), axis=1, keepdims=True)
assert np.max(np.abs(np.abs(np.sum(back * un, 1)) - 1)) < 1e-5
sgn = np.where(W0.sum(axis=1, keepdims=True) < 0, -1.0, 1.0)
W0 = sgn * np.maximum(sgn * W0, 0.0)
sgn = jnp.asarray(sgn, jnp.float32)
scale = float(1 << (a.brot - 1)); h = 0.5 / scale


def loss(params, xi):
    th, w = params
    u = decode(th + a.nu * h * xi).reshape(R, B, N)
    A = prob.A(u, w)
    H = A.T @ A - prob.T
    return 1e4 * jnp.sum(H * H)


sched = optax.cosine_decay_schedule(a.lr, a.steps, alpha=0.02)
opt = optax.adam(sched)
params = (jnp.asarray(th0, jnp.float32), jnp.asarray(W0, jnp.float32))
state = opt.init(params)


@jax.jit
def chunk(params, state, key):
    def body(_, c):
        p, s, k = c
        k, sub = jax.random.split(k)
        xi = jax.random.uniform(sub, p[0].shape, jnp.float32, -1.0, 1.0)
        g = jax.grad(loss)(p, xi)
        upd, s = opt.update(g, s, p)
        p = optax.apply_updates(p, upd)
        p = (p[0], sgn * jnp.maximum(sgn * p[1], 0.0))
        return p, s, k
    return jax.lax.fori_loop(0, 1000, body, (params, state, key))


def evaluate(params):
    th = np.asarray(params[0], np.float64); w = np.asarray(params[1], np.float64)
    e_clean, _ = prob.exact(np.asarray(decode(jnp.asarray(th))).reshape(R, B, N), w)
    thr = np.round(th * scale) / scale
    e_round, _ = prob.exact(np.asarray(decode(jnp.asarray(thr))).reshape(R, B, N), w)
    return e_clean, e_round


key = jax.random.key(a.seed); t0 = time.time()
e0 = evaluate(params)
print(f'start: clean {1e3*e0[0]:.3f}  nearest-round (w fixed) {1e3*e0[1]:.2f} mHa', flush=True)
for done in range(1000, a.steps + 1, 1000):
    key, sub = jax.random.split(key)
    params, state, _ = chunk(params, state, sub)
    if done % 2000 == 0 or done == a.steps:
        ec, er = evaluate(params)
        print(f'{done:6d} t={time.time()-t0:5.0f}s clean {1e3*ec:.3f}  nearest-round {1e3*er:.2f} mHa', flush=True)
th = np.asarray(params[0], np.float64)
np.savez(a.out, U=np.asarray(decode(jnp.asarray(th))).reshape(R, B, N), W=np.asarray(params[1]), theta=th, edges=EDGES)
