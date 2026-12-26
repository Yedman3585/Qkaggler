"""Own Levenberg-Marquardt (Gauss-Newton + PCG) fitter for the continuous DF-THC factors, float64 (CPU or GPU).

Model (scratch/chem_fit/target.py conventions): A[(r,c), p] = sum_b w[r,b,c] phi[r,b,p], phi = sm * (u (x) u)_packed,
u = U / |U|;  f = 1/2 || A^T A - T' ||_F^2,  error_2 = sqrt(2 f).

Gauss-Newton product without P x P matrices: for a step v, dA = J_A v and
    J^T J v = vjp_A( 2 [ (A dA^T) A + (A A^T) dA ] ),
because d(A^T A) = dA^T A + A^T dA and the adjoint of E -> <E, A^T A> at A is 2 A E for symmetric E.
The gradient is vjp_A( 2 [ (A A^T) A - A T' ] ).  D(w) is not in the objective; it is reported, and a
first-order D term (kappa * dD/dw) can be added to the gradient.

    python gnfit.py START.npz OUT.npz [--steps 200] [--cg 80] [--lam 1e-3] [--kappa 0]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CHEM_FIT = Path(__file__).resolve().parents[2] / 'chem_fit'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--cg', type=int, default=80)
    ap.add_argument('--cgtol', type=float, default=3e-2)
    ap.add_argument('--lam', type=float, default=1e-3)
    ap.add_argument('--lam-min', type=float, default=1e-6)
    ap.add_argument('--kappa', type=float, default=0.0, help='weight of D(w) (first-order term only)')
    ap.add_argument('--save-every', type=int, default=10)
    ap.add_argument('--time-limit', type=float, default=0.0, help='stop after this many seconds (0 = none)')
    a = ap.parse_args()

    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp

    z = np.load(CHEM_FIT / 'target.npz')
    T = jnp.asarray(z['Tw'], jnp.float64)
    I = jnp.asarray(z['i']); J = jnp.asarray(z['j']); sm = jnp.asarray(z['sm'], jnp.float64)
    T2 = float(np.sum(z['Tw'] ** 2))
    s = np.load(a.start)
    U0 = np.asarray(s['U'], np.float64); W0 = np.asarray(s['W'], np.float64)
    R, B, C = W0.shape
    N = U0.shape[2]
    RC = R * C
    U0 = U0 / np.linalg.norm(U0, axis=2, keepdims=True)

    def amap(U, W):
        u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
        ph = sm * (u[:, :, I] * u[:, :, J])                       # (R,B,P)
        return jnp.einsum('rbc,rbp->rcp', W, ph).reshape(RC, -1)

    def Dw(W):
        return 0.5 * jnp.sum(jnp.sum(jnp.abs(W), axis=1) ** 2 - jnp.sum(W, axis=1) ** 2)

    @jax.jit
    def evaluate(U, W):
        A = amap(U, W)
        AAt = A @ A.T
        AT = A @ T
        f = 0.5 * (jnp.sum(AAt * AAt) - 2.0 * jnp.sum(AT * A) + T2)
        return f, A, AAt, AT

    @jax.jit
    def gradient(U, W, A, AAt, AT):
        _, vjp = jax.vjp(amap, U, W)
        gU, gW = vjp(2.0 * (AAt @ A - AT))
        if a.kappa > 0:
            gW = gW + a.kappa * jax.grad(Dw)(W)
        return gU, gW

    @jax.jit
    def precond_diag(U, W, A):
        an2 = jnp.sum(A * A, axis=1).reshape(R, C)                # |a_rc|^2
        u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
        ph = sm * (u[:, :, I] * u[:, :, J])
        g = jnp.einsum('rbp,rcp->rbc', ph, A.reshape(R, C, -1))   # phi_rb . a_rc
        dW = 2.0 * (an2[:, None, :] + g * g)
        dU = 4.0 * jnp.sum(W * W * an2[:, None, :], axis=2)       # (R,B)
        return jnp.broadcast_to(dU[:, :, None], U.shape) + 1e-30, dW + 1e-30

    @jax.jit
    def solve(U, W, A, AAt, gU, gW, dgU, dgW, lam):
        u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
        proj = lambda x: x - jnp.sum(x * u, axis=2, keepdims=True) * u
        _, jvp = jax.linearize(amap, U, W)
        vjp = jax.linear_transpose(jvp, U, W)

        def op(pU, pW):
            dA = jvp(pU, pW)
            oU, oW = vjp(2.0 * ((A @ dA.T) @ A + AAt @ dA))
            return proj(oU) + lam * dgU * pU, oW + lam * dgW * pW

        mU, mW = 1.0 / ((1.0 + lam) * dgU), 1.0 / ((1.0 + lam) * dgW)
        bU, bW = -proj(gU), -gW
        zU, zW = proj(mU * bU), mW * bW
        rz0 = jnp.sum(bU * zU) + jnp.sum(bW * zW)
        tol2 = (a.cgtol ** 2) * rz0

        def cond(st):
            return (st[0] < a.cg) & (st[7] > tol2)

        def body(st):
            k, xU, xW, rU, rW, pU, pW, rz = st
            qU, qW = op(pU, pW)
            al = rz / jnp.maximum(jnp.sum(pU * qU) + jnp.sum(pW * qW), 1e-300)
            xU, xW = xU + al * pU, xW + al * pW
            rU, rW = rU - al * qU, rW - al * qW
            yU, yW = proj(mU * rU), mW * rW
            rz2 = jnp.sum(rU * yU) + jnp.sum(rW * yW)
            be = rz2 / jnp.maximum(rz, 1e-300)
            return k + 1, xU, xW, rU, rW, yU + be * pU, yW + be * pW, rz2

        st = jax.lax.while_loop(cond, body, (0, jnp.zeros_like(bU), jnp.zeros_like(bW), bU, bW, zU, zW, rz0))
        dU, dW = proj(st[1]), st[2]
        qU, qW = op(dU, dW)
        pred = -(jnp.sum(gU * dU) + jnp.sum(gW * dW) + 0.5 * (jnp.sum(qU * dU) + jnp.sum(qW * dW)))
        return dU, dW, pred, st[0]

    U = jnp.asarray(U0); W = jnp.asarray(W0)
    f, A, AAt, AT = evaluate(U, W)
    f = float(f)
    t0 = time.time()
    print(f'start {a.start.name}: {R}x{B}x{C} error_2 {1e3 * np.sqrt(2 * f):.4f} mHa  D {float(Dw(W)):.2f}  '
          f'device {jax.devices()[0].platform}', flush=True)
    lam = a.lam
    best = (f, np.asarray(U), np.asarray(W))
    for step in range(1, a.steps + 1):
        gU, gW = gradient(U, W, A, AAt, AT)
        dgU, dgW = precond_diag(U, W, A)
        accepted = False
        for _ in range(6):
            dU, dW, pred, ncg = solve(U, W, A, AAt, gU, gW, dgU, dgW, lam)
            pred = float(pred)
            for alpha in (1.0, 0.5, 0.25):
                U2 = U + alpha * dU
                U2 = U2 / jnp.linalg.norm(U2, axis=2, keepdims=True)
                W2 = W + alpha * dW
                f2, A2, AAt2, AT2 = evaluate(U2, W2)
                f2 = float(f2)
                if f2 < f:
                    rho = (f - f2) / max(alpha * pred, 1e-300)
                    if alpha == 1.0 and rho > 0.5:
                        lam = max(lam * 0.5, a.lam_min)
                    elif alpha < 1.0 or rho < 0.25:
                        lam = lam * 2.0
                    U, W, f, A, AAt, AT = U2, W2, f2, A2, AAt2, AT2
                    accepted = True
                    break
            if accepted:
                break
            lam *= 4.0
        if not accepted:
            print(f'  step {step}: no decrease at lam {lam:.2e}, stop', flush=True)
            break
        if f < best[0]:
            best = (f, np.asarray(U), np.asarray(W))
        if step % 5 == 0 or step <= 3:
            print(f'  step {step:4d}: error_2 {1e3 * np.sqrt(2 * f):.4f} mHa  D {float(Dw(W)):.2f}  cg {int(ncg):3d}  '
                  f'a {alpha:.2f}  lam {lam:.1e}  ({time.time() - t0:.0f}s)', flush=True)
        if step % a.save_every == 0:
            np.savez(a.out, U=best[1], W=best[2])
        if a.time_limit and time.time() - t0 > a.time_limit:
            print('  time limit', flush=True)
            break
    np.savez(a.out, U=best[1], W=best[2])
    print(f'best error_2 {1e3 * np.sqrt(2 * best[0]):.4f} mHa -> {a.out}  ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
