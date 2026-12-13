"""Curriculum v2: phase 1 = Adam on site-weighted error + rho * sum |u|_1 (normalized u), phase 2 plain Adam,
then optional L-BFGS.   python run_curr2.py SEED OUT --beta 10 --rho 3e-4 --phase1 15000 --phase2 15000 --lbfgs 20000"""
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('seed'); ap.add_argument('out')
ap.add_argument('--beta', type=float, default=10.0)
ap.add_argument('--rho', type=float, default=3e-4)
ap.add_argument('--phase1', type=int, default=15000)
ap.add_argument('--phase2', type=int, default=15000)
ap.add_argument('--lbfgs', type=int, default=0)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--kappa', type=float, default=1e-5)
a = ap.parse_args()
import jax, jax.numpy as jnp
from fitlib import Problem, make_loss, adam_run, lbfgs_run, site_weight
prob = Problem(jnp.float32)
z = np.load(a.seed)
p = (jnp.asarray(z['U'], jnp.float32), jnp.asarray(z['W'], jnp.float32))
t0 = time.time(); best = [1e9]


def report(done, q, v):
    if done % 5000 == 0:
        e, D = prob.exact(*q)
        u = np.asarray(q[0]); u = u / np.linalg.norm(u, axis=2, keepdims=True)
        pr = float(np.mean(1 / np.sum(u ** 4, axis=2)))
        print(f'{done:7d} t={time.time()-t0:6.0f}s error_2={1e3*e:.3f} mHa D={D:.2f} PR={pr:.2f}', flush=True)
        if e < best[0]:
            best[0] = e; np.savez(a.out, U=np.asarray(q[0]), W=np.asarray(q[1]), err=e, D=D)


Mw = site_weight(prob, a.beta)


def f1(params):
    U, w = params
    A = prob.A(U, w)
    H = A.T @ A - prob.T
    u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
    return 1e4 * (jnp.sum(Mw * H * H) + a.kappa * prob.Dw(w)) + a.rho * jnp.sum(jnp.abs(u))


print('phase 1 (weighted + L1)', flush=True)
p = adam_run(f1, p, a.phase1, a.lr, a.lr * 0.1, chunk=1000, report=report)
print('phase 2 (plain)', flush=True)
p = adam_run(make_loss(prob, a.kappa), p, a.phase2, a.lr * 0.3, 1e-5, chunk=1000, report=report)
if a.lbfgs:
    p = lbfgs_run(make_loss(prob, a.kappa), p, a.lbfgs, chunk=1000, report=lambda d, q, v: report(d * 5, q, v))
e, D = prob.exact(*p)
print('final error_2', 1e3 * e, 'D', D, flush=True)
if e < best[0]:
    np.savez(a.out, U=np.asarray(p[0]), W=np.asarray(p[1]), err=e, D=D)
