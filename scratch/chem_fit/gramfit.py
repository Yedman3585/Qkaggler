"""Gram-form error_2 (float64, CPU or GPU) and an L-BFGS driver.

error_2^2 = |A A^T|_F^2 - 2 sum_l lam_l |A v_l|^2 + |T|^2  with T' = sum_l lam_l v_l v_l^T truncated to the
L largest |lam| (the dropped tail is < 1e-8 Ha^2 here).  Cost ~ 2 RC P L + 2 (RC)^2 P instead of 2 RC P^2.

    python gramfit.py IN.npz OUT.npz --iters 20000 --kappa 1e-5 [--L 1100] [--gpu]
"""
from __future__ import annotations
import argparse, time
import numpy as np
from target import load

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--iters', type=int, default=20000)
ap.add_argument('--kappa', type=float, default=1e-5)
ap.add_argument('--L', type=int, default=1100)
ap.add_argument('--gpu', action='store_true')
ap.add_argument('--chunk', type=int, default=500)
ap.add_argument('--memory', type=int, default=30)
ap.add_argument('--f32', action='store_true')
a = ap.parse_args()
import jax
if not a.f32:
    jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import optax
dev = jax.devices()[0] if a.gpu else jax.devices('cpu')[0]
dt = jnp.float32 if a.f32 else jnp.float64

z = load()
lam, V = np.linalg.eigh(z['Tw'])
o = np.argsort(np.abs(lam))[::-1][:a.L]
lamL, VL = lam[o], V[:, o]
T2 = float(np.sum(z['Tw'] ** 2))
tail = float(np.sum(lam ** 2) - np.sum(lamL ** 2))
put = lambda x, d=dt: jax.device_put(jnp.asarray(x, d), dev)
VLd, lamd = put(VL), put(lamL)
i_, j_, sm = put(z['i'], jnp.int32), put(z['j'], jnp.int32), put(z['sm'])
print(f'L={a.L} dropped tail |lam|^2 = {tail:.3e}', flush=True)


def Amat(U, W):
    u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
    ph = u[:, :, i_] * u[:, :, j_] * sm
    return jnp.einsum('rbc,rbp->rcp', W, ph).reshape(-1, ph.shape[-1])


def err2sq(U, W):
    A = Amat(U, W)
    G = A @ A.T
    AV = A @ VLd
    return jnp.sum(G * G) - 2 * jnp.sum(lamd * jnp.sum(AV * AV, axis=0)) + T2


def Dw(W):
    return 0.5 * jnp.sum(jnp.sum(jnp.abs(W), axis=1) ** 2 - jnp.sum(W, axis=1) ** 2)


def f(p):
    return 1e4 * (err2sq(*p) + a.kappa * Dw(p[1]))


def exact(U, W):
    U = np.asarray(U, np.float64); W = np.asarray(W, np.float64)
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    ph = u[:, :, z['i']] * u[:, :, z['j']] * z['sm']
    A = np.einsum('rbc,rbp->rcp', W, ph).reshape(-1, ph.shape[-1])
    H = A.T @ A - z['Tw']
    D = 0.5 * np.sum(np.sum(np.abs(W), axis=1) ** 2 - np.sum(W, axis=1) ** 2)
    return float(np.sqrt(np.sum(H * H))), float(D)


if __name__ == '__main__':
    zz = np.load(a.inp)
    p = (put(zz['U']), put(zz['W']))
    e0 = exact(*p)
    print('start exact', e0, ' gram-form', float(jnp.sqrt(err2sq(*p))), flush=True)
    opt = optax.lbfgs(memory_size=a.memory)
    vg = optax.value_and_grad_from_state(f)

    @jax.jit
    def run(p, s):
        def body(_, c):
            p, s = c
            v, g = vg(p, state=s)
            upd, s = opt.update(g, s, p, value=v, grad=g, value_fn=f)
            return optax.apply_updates(p, upd), s
        return jax.lax.fori_loop(0, a.chunk, body, (p, s))
    s = opt.init(p)
    t0 = time.time(); best = e0[0]; done = 0
    while done < a.iters:
        p, s = run(p, s)
        done += a.chunk
        e, D = exact(*p)
        print(f'{done:7d} it t={time.time()-t0:7.0f}s error_2={1e3*e:.3f} mHa D={D:.2f}', flush=True)
        if e < best:
            best = e
            np.savez(a.out, U=np.asarray(p[0]), W=np.asarray(p[1]), err=e, D=D)
