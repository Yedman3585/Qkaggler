"""Block-coordinate L-BFGS for nonnegative DF-THC: fit one group (U_r, V_r) to T - sum_{r' != r} A_r'^T A_r',
then the next group; sweeps over all groups.

    python blockfit.py START.npz OUT.npz --sweeps 5 --iters 1500
"""
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('start'); ap.add_argument('out')
ap.add_argument('--sweeps', type=int, default=5)
ap.add_argument('--iters', type=int, default=1500)
ap.add_argument('--order', default='seq')
a = ap.parse_args()
import jax, jax.numpy as jnp
from fitlib import Problem, lbfgs_run
prob = Problem(jnp.float32)
z = np.load(a.start)
U = np.asarray(z['U'], np.float32)
V = np.asarray(z['V'] if 'V' in z.files else np.sqrt(np.clip(z['W'], 0, None)), np.float32)
R = U.shape[0]
i, j, sm = prob.i, prob.j, prob.sm


def A_r(Ur, Vr):
    u = Ur / jnp.linalg.norm(Ur, axis=1, keepdims=True)
    ph = u[:, i] * u[:, j] * sm                      # (B, P)
    return (Vr * Vr).T @ ph                          # (C, P)


@jax.jit
def gram_all(U, V):
    G = jnp.zeros_like(prob.T)
    for r in range(R):
        Ar = A_r(U[r], V[r])
        G = G + Ar.T @ Ar
    return G


t0 = time.time()
e, _ = prob.exact(U, V ** 2)
best = e
print(f'start error_2 {1e3*e:.3f} mHa', flush=True)
rng = np.random.default_rng(0)
for sw in range(a.sweeps):
    order = list(range(R)) if a.order == 'seq' else list(rng.permutation(R))
    for r in order:
        Uj, Vj = jnp.asarray(U), jnp.asarray(V)
        Ar0 = A_r(Uj[r], Vj[r])
        Tr = prob.T - (gram_all(Uj, Vj) - Ar0.T @ Ar0)

        def f(p, Tr=Tr):
            Ar = A_r(*p)
            H = Ar.T @ Ar - Tr
            return 1e4 * jnp.sum(H * H)
        p = lbfgs_run(f, (Uj[r], Vj[r]), a.iters, chunk=a.iters)
        U[r] = np.asarray(p[0]); V[r] = np.asarray(p[1])
    e, _ = prob.exact(U, V ** 2)
    print(f'sweep {sw+1}: error_2 {1e3*e:.3f} mHa  t={time.time()-t0:.0f}s', flush=True)
    if e < best:
        best = e
        np.savez(a.out, U=U, W=V ** 2, V=V, err=e, D=0.0)
print('final error_2', 1e3 * best, flush=True)
