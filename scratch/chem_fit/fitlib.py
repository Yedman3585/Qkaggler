"""Own DF-THC fitter (clean slate): error_2 in packed weighted pair space, JAX on GPU or CPU.

loss = error_2^2 + kappa * D(w),   error_2 = || A'^T A' - T' ||_F  (see target.py),
D(w) = 1/2 sum_rc [ (sum_b |w_rbc|)^2 - (sum_b w_rbc)^2 ]   (zero when every X_rc is semidefinite).
"""
from __future__ import annotations
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from target import load

N = 76


class Problem:
    def __init__(self, dtype=jnp.float32, device=None):
        z = load()
        self.dtype = dtype
        self.dev = device or jax.devices()[0]
        put = lambda a, dt=dtype: jax.device_put(jnp.asarray(a, dt), self.dev)
        self.T = put(z['Tw'])
        self.i = put(z['i'], jnp.int32)
        self.j = put(z['j'], jnp.int32)
        self.sm = put(z['sm'])
        self.Tnorm2 = float(np.sum(z['Tw'] ** 2))
        self.Tw64 = z['Tw']
        self.i64, self.j64, self.sm64 = z['i'], z['j'], z['sm']

    def A(self, U, w):
        u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
        ph = u[:, :, self.i] * u[:, :, self.j] * self.sm               # (R,B,P)
        return jnp.einsum('rbc,rbp->rcp', w, ph).reshape(-1, ph.shape[-1])

    def err2sq(self, U, w):
        A = self.A(U, w)
        H = A.T @ A - self.T
        return jnp.sum(H * H)

    @staticmethod
    def Dw(w):
        return 0.5 * jnp.sum(jnp.sum(jnp.abs(w), axis=1) ** 2 - jnp.sum(w, axis=1) ** 2)

    def exact(self, U, w):
        """error_2 (Ha) and D(w) in float64 numpy."""
        U = np.asarray(U, np.float64); w = np.asarray(w, np.float64)
        u = U / np.linalg.norm(U, axis=2, keepdims=True)
        ph = u[:, :, self.i64] * u[:, :, self.j64] * self.sm64
        A = np.einsum('rbc,rbp->rcp', w, ph).reshape(-1, ph.shape[-1])
        H = A.T @ A - self.Tw64
        D = 0.5 * np.sum(np.sum(np.abs(w), axis=1) ** 2 - np.sum(w, axis=1) ** 2)
        return float(np.sqrt(np.sum(H * H))), float(D)


def make_loss(prob: Problem, kappa: float, scale: float = 1e4):
    def f(params):
        U, w = params
        return scale * (prob.err2sq(U, w) + kappa * prob.Dw(w))
    return f


def adam_run(f, params, steps, lr_hi, lr_lo, chunk=500, report=None, warm=200):
    sched = optax.join_schedules([optax.linear_schedule(lr_hi * 0.1, lr_hi, warm),
                                  optax.cosine_decay_schedule(lr_hi, max(steps - warm, 1), alpha=lr_lo / lr_hi)], [warm])
    opt = optax.adam(sched)
    state = opt.init(params)
    vg = jax.value_and_grad(f)

    @jax.jit
    def run(p, s):
        def body(_, c):
            p, s, _v = c
            v, g = vg(p)
            upd, s = opt.update(g, s, p)
            return optax.apply_updates(p, upd), s, v
        return jax.lax.fori_loop(0, chunk, body, (p, s, jnp.zeros((), p[0].dtype)))
    done = 0
    while done < steps:
        params, state, v = run(params, state)
        done += chunk
        if report and report(done, params, float(v)) is False:
            break
    return params


def lbfgs_run(f, params, iters, chunk=200, memory=30, report=None):
    opt = optax.lbfgs(memory_size=memory)
    vg = optax.value_and_grad_from_state(f)

    @jax.jit
    def run(p, s):
        def body(_, c):
            p, s = c
            v, g = vg(p, state=s)
            upd, s = opt.update(g, s, p, value=v, grad=g, value_fn=f)
            return optax.apply_updates(p, upd), s
        return jax.lax.fori_loop(0, chunk, body, (p, s))
    state = opt.init(params)
    done = 0
    while done < iters:
        params, state = run(params, state)
        done += chunk
        if report and report(done, params, None) is False:
            break
    return params


class GramProblem(Problem):
    """Same objective, Gram form: |A A^T|^2 - 2 sum_l lam_l |A v_l|^2 + |T|^2 (T truncated to L eigenpairs).
    In float32 the value suffers cancellation (use for gradient-only optimizers); gradients are accurate."""

    def __init__(self, dtype=jnp.float32, device=None, L=1100):
        super().__init__(dtype, device)
        lam, V = np.linalg.eigh(self.Tw64)
        o = np.argsort(np.abs(lam))[::-1][:L]
        self.VL = jax.device_put(jnp.asarray(V[:, o], dtype), self.dev)
        self.lamL = jax.device_put(jnp.asarray(lam[o], dtype), self.dev)
        self.T = None   # free the P x P target on the device

    def err2sq(self, U, w):
        A = self.A(U, w)
        G = A @ A.T
        AV = A @ self.VL
        return jnp.sum(G * G) - 2 * jnp.sum(self.lamL * jnp.sum(AV * AV, axis=0)) + self.Tnorm2


SITES = [[2,3,4,5,6],[16,17,18,19,20],[21,22,23,24,25],[26,27,28,29,30],[44,45,46,47,48],[49,50,51,52,53],
         [54,55,56,57,58],[68,69,70,71,72],[7,12,14],[8,13,15],[9,10,11],[31,32,34],[33,39,40],[41,42,43],
         [59,60,63],[61,62,66],[64,65,67],[35,36,37,38],[0,1],[73,74,75]]


def site_weight(prob, beta):
    """elementwise weight 1 + beta on every H entry that involves an inter-site off-diagonal pair"""
    site = np.full(76, -1)
    for s, o in enumerate(SITES):
        site[o] = s
    inter = (site[prob.i64] != site[prob.j64])
    m = 1.0 + beta * (inter[:, None] | inter[None, :])
    return jax.device_put(jnp.asarray(m, prob.dtype), prob.dev)


def make_weighted_loss(prob, kappa, Mw, scale=1e4):
    def f(params):
        U, w = params
        A = prob.A(U, w)
        H = A.T @ A - prob.T
        return scale * (jnp.sum(Mw * H * H) + kappa * prob.Dw(w))
    return f


def relative_weight(prob, gamma, cap=1e3):
    """M_ab = (d_a d_b)^(-gamma/2) / (same on the Coulomb block median), d = diag(T'); capped."""
    d = np.clip(np.diag(prob.Tw64), 1e-8, None)
    m = (d[:, None] * d[None, :]) ** (-gamma / 2)
    dd = prob.i64 == prob.j64
    m /= np.median(m[np.ix_(dd, dd)])
    m = np.minimum(np.maximum(m, 1.0), cap)
    return jax.device_put(jnp.asarray(m, prob.dtype), prob.dev)
