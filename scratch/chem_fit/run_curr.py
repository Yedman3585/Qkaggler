"""Curriculum: Adam with inter-site pair entries up-weighted by (1 + beta), then plain Adam, then L-BFGS.

    python run_curr.py SEED.npz OUT.npz --beta 4 --phase1 15000 --phase2 15000 --lbfgs 0
"""
import argparse, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('seed'); ap.add_argument('out')
ap.add_argument('--beta', type=float, default=4.0)
ap.add_argument('--phase1', type=int, default=15000)
ap.add_argument('--phase2', type=int, default=15000)
ap.add_argument('--lbfgs', type=int, default=0)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--kappa', type=float, default=1e-5)
ap.add_argument('--gamma', type=float, default=0.0)
ap.add_argument('--cap', type=float, default=1e3)
a = ap.parse_args()
import jax, jax.numpy as jnp
from fitlib import Problem, make_loss, adam_run, lbfgs_run, site_weight, make_weighted_loss, relative_weight
prob = Problem(jnp.float32)
z = np.load(a.seed)
p = (jnp.asarray(z['U'], jnp.float32), jnp.asarray(z['W'], jnp.float32))
t0 = time.time(); best = [1e9]


def report(done, q, v):
    if done % 5000 == 0:
        e, D = prob.exact(*q)
        print(f'{done:7d} t={time.time()-t0:6.0f}s error_2={1e3*e:.3f} mHa D={D:.2f}', flush=True)
        if e < best[0]:
            best[0] = e; np.savez(a.out, U=np.asarray(q[0]), W=np.asarray(q[1]), err=e, D=D)


Mw = relative_weight(prob, a.gamma, a.cap) if a.gamma > 0 else site_weight(prob, a.beta)
print('phase 1 (weighted)', flush=True)
p = adam_run(make_weighted_loss(prob, a.kappa, Mw), p, a.phase1, a.lr, a.lr * 0.1, chunk=1000, report=report)
print('phase 2 (plain)', flush=True)
p = adam_run(make_loss(prob, a.kappa), p, a.phase2, a.lr * 0.3, 1e-5, chunk=1000, report=report)
if a.lbfgs:
    p = lbfgs_run(make_loss(prob, a.kappa), p, a.lbfgs, chunk=1000, report=lambda d, q, v: report(d * 5, q, v))
e, D = prob.exact(*p)
print('final error_2', 1e3 * e, 'D', D, flush=True)
if e < best[0]:
    np.savez(a.out, U=np.asarray(p[0]), W=np.asarray(p[1]), err=e, D=D)
