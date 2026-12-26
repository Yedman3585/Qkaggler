"""Nonnegative DF-THC: W = V*V (every copy PSD, D(w) = 0 exactly). Phase 1 optionally site-weighted, phase 2 plain,
then optional L-BFGS (still on V).

    python run_nn.py SEED OUT --beta 10 --phase1 15000 --phase2 15000 --lbfgs 20000 [--init abs|relu]
"""
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('seed'); ap.add_argument('out')
ap.add_argument('--beta', type=float, default=0.0)
ap.add_argument('--phase1', type=int, default=15000)
ap.add_argument('--phase2', type=int, default=15000)
ap.add_argument('--lbfgs', type=int, default=0)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--init', default='abs')
ap.add_argument('--gamma', type=float, default=0.0)
ap.add_argument('--cap', type=float, default=100.0)
ap.add_argument('--rho', type=float, default=0.0, help='phase-1 L1 on normalized u')
ap.add_argument('--sigma', type=float, default=0.0, help='phase-1 site group lasso on normalized u')
a = ap.parse_args()
import jax, jax.numpy as jnp
from fitlib import Problem, adam_run, lbfgs_run, site_weight, relative_weight, SITES
prob = Problem(jnp.float32)
z = np.load(a.seed)
W0 = z['W']
if 'V' in z.files:
    V0 = z['V']
elif a.init == 'abs':
    V0 = np.sqrt(np.abs(W0))
else:
    V0 = np.sqrt(np.clip(W0, 0, None)) + 1e-3
p = (jnp.asarray(z['U'], jnp.float32), jnp.asarray(V0, jnp.float32))
t0 = time.time(); best = [1e9]


def report(done, q, v):
    if done % 5000 == 0:
        W = np.asarray(q[1]) ** 2
        e, D = prob.exact(np.asarray(q[0]), W)
        u = np.asarray(q[0]); u = u / np.linalg.norm(u, axis=2, keepdims=True)
        pr = float(np.mean(1 / np.sum(u ** 4, axis=2)))
        print(f'{done:7d} t={time.time()-t0:6.0f}s error_2={1e3*e:.3f} mHa D={D:.3f} PR={pr:.2f}', flush=True)
        if e < best[0]:
            best[0] = e; np.savez(a.out, U=np.asarray(q[0]), W=W, V=np.asarray(q[1]), err=e, D=D)


Ms = np.zeros((76, len(SITES)), np.float32)
for _s, _o in enumerate(SITES):
    Ms[_o, _s] = 1.0
Ms = jnp.asarray(Ms)


def make(Mw, rho=0.0, sigma=0.0):
    def f(params):
        U, V = params
        A = prob.A(U, V * V)
        H = A.T @ A - prob.T
        out = 1e4 * (jnp.sum(H * H) if Mw is None else jnp.sum(Mw * H * H))
        if rho:
            out = out + rho * jnp.sum(jnp.abs(U / jnp.linalg.norm(U, axis=2, keepdims=True)))
        if sigma:
            q = U * U / jnp.sum(U * U, axis=2, keepdims=True)
            out = out + sigma * jnp.sum(jnp.sqrt(q @ Ms + 1e-12))
        return out
    return f


e0, _ = prob.exact(z['U'], np.asarray(V0) ** 2)
print('start (nonneg projection)', 1e3 * e0, flush=True)
if a.phase1:
    print('phase 1', 'weighted' if (a.beta or a.gamma) else 'plain', flush=True)
    Mw = relative_weight(prob, a.gamma, a.cap) if a.gamma > 0 else (site_weight(prob, a.beta) if a.beta else None)
    p = adam_run(make(Mw, a.rho, a.sigma), p, a.phase1, a.lr, a.lr * 0.1, chunk=1000, report=report)
if a.phase2:
    print('phase 2 (plain)', flush=True)
    p = adam_run(make(None), p, a.phase2, a.lr * 0.3, 1e-5, chunk=1000, report=report)
if a.lbfgs:
    print('lbfgs', flush=True)
    p = lbfgs_run(make(None), p, a.lbfgs, chunk=1000, report=lambda d, q, v: report(d * 5, q, v))
W = np.asarray(p[1]) ** 2
e, D = prob.exact(np.asarray(p[0]), W)
print('final error_2', 1e3 * e, 'D', D, flush=True)
if e < best[0]:
    np.savez(a.out, U=np.asarray(p[0]), W=W, V=np.asarray(p[1]), err=e, D=D)
