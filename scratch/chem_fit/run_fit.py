"""Fit (U, w) from a seed: Adam (f32, GPU) then optional L-BFGS; exact f64 error_2 at checkpoints.

    python run_fit.py SEED.npz OUT.npz --adam 20000 --lr 3e-3 --lbfgs 0 --kappa 1e-4 [--f64] [--cpu]
SEED.npz holds U (R,B,76) and W (R,B,C); 'random R B C' builds a random seed.
"""
from __future__ import annotations
import argparse, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('seed'); ap.add_argument('out')
ap.add_argument('--shape', type=int, nargs=3)
ap.add_argument('--adam', type=int, default=20000)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--lr-lo', type=float, default=1e-5)
ap.add_argument('--lbfgs', type=int, default=0)
ap.add_argument('--kappa', type=float, default=1e-4)
ap.add_argument('--f64', action='store_true'); ap.add_argument('--cpu', action='store_true')
ap.add_argument('--chunk', type=int, default=1000)
ap.add_argument('--exact-every', type=int, default=5)
ap.add_argument('--wscale', type=float, default=1.0)
a = ap.parse_args()
import jax
if a.f64:
    jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from fitlib import Problem, make_loss, adam_run, lbfgs_run

dev = jax.devices('cpu')[0] if a.cpu else jax.devices()[0]
prob = Problem(jnp.float64 if a.f64 else jnp.float32, dev)
if a.seed == 'random':
    R, B, C = a.shape
    rng = np.random.default_rng(1)
    U0 = rng.normal(size=(R, B, 76)); W0 = 0.05 * rng.normal(size=(R, B, C))
else:
    z = np.load(a.seed); U0, W0 = z['U'], z['W'] * a.wscale
print('shape', U0.shape, W0.shape, 'start exact', prob.exact(U0, W0), flush=True)
params = (jax.device_put(jnp.asarray(U0, prob.dtype), dev), jax.device_put(jnp.asarray(W0, prob.dtype), dev))
f = make_loss(prob, a.kappa)
t0 = time.time(); best = [1e9]; cnt = [0]


def report(done, p, v):
    cnt[0] += 1
    line = f'{done:7d} it  t={time.time()-t0:7.0f}s  loss={v if v is None else round(v, 5)}'
    if cnt[0] % a.exact_every == 0:
        e, D = prob.exact(*p)
        line += f'  error_2={1e3*e:.3f} mHa  D={D:.2f}'
        if e < best[0]:
            best[0] = e
            np.savez(a.out, U=np.asarray(p[0]), W=np.asarray(p[1]), err=e, D=D)
    print(line, flush=True)


if a.adam:
    params = adam_run(f, params, a.adam, a.lr, a.lr_lo, chunk=a.chunk, report=report)
if a.lbfgs:
    cnt[0] = 0
    params = lbfgs_run(f, params, a.lbfgs, chunk=a.chunk // 5 or 1, report=report)
e, D = prob.exact(*params)
print('final error_2 mHa', 1e3 * e, 'D', D, flush=True)
if e < best[0]:
    np.savez(a.out, U=np.asarray(params[0]), W=np.asarray(params[1]), err=e, D=D)
