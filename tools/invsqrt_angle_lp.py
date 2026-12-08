"""Re-optimise the rotation angles of an invsqrt circuit for the largest phase margin (cheaper rotation synthesis).

The verifier prices every rotation at 0.56 log2(1/eps) + 5.3 T with eps = pi * min_x(tol(x) - |err(x)|) / n_rot,
so the smallest absolute margin over all x sets the price of all 33 rotations.  With the bits b_r(x) that each
rotation sees (from `invsim --dump`), the phase error is affine in the angles:
    err(x) = err0(x) + sum_r d_r b_r(x)
so the angles that maximise the margin m come from an LP: max m s.t. |err(x)| <= tol(x) - m for every x.
Solved by cutting planes over all 3,133,452 inputs (HiGHS through scipy).

    python tools/invsqrt_angle_lp.py rot.bin ref.bin [--out new_angles.txt]
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.optimize import linprog


def load(rot_path, ref_path):
    with open(ref_path, 'rb') as f:
        max_x = int(np.fromfile(f, np.uint64, 1)[0])
        target = np.fromfile(f, np.uint64, max_x)
        tol = np.fromfile(f, np.uint64, max_x)
    with open(rot_path, 'rb') as f:
        mx = int(np.fromfile(f, np.uint64, 1)[0]); assert mx == max_x
        nr = int(np.fromfile(f, np.uint32, 1)[0])
        nwx = (max_x + 63) // 64
        bits = np.fromfile(f, np.uint64, nr * nwx).reshape(nr, nwx)
        base = np.fromfile(f, np.uint64, max_x)
        ang = np.fromfile(f, np.uint64, nr)
    B = np.unpackbits(bits.view(np.uint8), axis=1, bitorder='little')[:, :max_x].astype(bool)   # nr x max_x
    return target, tol, B, base, ang


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('rot'); ap.add_argument('ref')
    ap.add_argument('--out', default=None)
    ap.add_argument('--batch', type=int, default=4000)
    a = ap.parse_args()
    target, tol, B, base, ang = load(a.rot, a.ref)
    nr, n = B.shape
    theta = base.copy()
    for r in range(nr):
        theta[B[r]] += ang[r]
    err0 = (theta - target).view(np.int64).astype(np.float64)
    tolf = tol.astype(np.float64)
    margin0 = tolf - np.abs(err0)
    i0 = int(np.argmin(margin0))
    print(f'{nr} rotations, {n} inputs; current min margin {margin0[i0]:.6g} units at x={i0 + 1}, '
          f'worst ratio {np.max(np.abs(err0) / tolf):.10f}')
    Bf = B.T.astype(np.float64)   # n x nr (only rows in the active set are used)
    S = 1e-6                       # work in micro-units
    active = set(np.argsort(margin0)[:a.batch].tolist())
    d = np.zeros(nr)
    for it in range(50):
        idx = np.array(sorted(active))
        Bi = Bf[idx]
        # variables [d_0..d_{nr-1}, m]; maximise m  <=>  minimise -m
        # e0 + B d + m <= tol ;  -e0 - B d + m <= tol
        A = np.vstack([np.hstack([Bi, np.ones((len(idx), 1))]), np.hstack([-Bi, np.ones((len(idx), 1))])])
        b = np.concatenate([tolf[idx] - err0[idx], tolf[idx] + err0[idx]]) * S
        c = np.zeros(nr + 1); c[-1] = -1
        res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * nr + [(0, None)], method='highs')
        if res.status != 0:
            print('LP failed', res.message); return
        d = res.x[:nr] / S
        m_lp = res.x[-1] / S
        err = err0 + Bf @ d
        marg = tolf - np.abs(err)
        mn = marg.min()
        print(f'iter {it}: active {len(idx)}  LP margin {m_lp:.6g}  true min margin {mn:.6g} at x={int(np.argmin(marg)) + 1}')
        if mn >= m_lp * (1 - 1e-6) - 1:
            break
        viol = np.argsort(marg)[:a.batch]
        active.update(viol.tolist())
    eps0 = math.pi * margin0[i0] / 2**64 / nr
    eps1 = math.pi * mn / 2**64 / nr
    t0 = nr * (0.56 * math.log2(1 / eps0) + 5.3)
    t1 = nr * (0.56 * math.log2(1 / eps1) + 5.3)
    print(f'eps {eps0:.4e} -> {eps1:.4e};  rotation T {t0:.3f} -> {t1:.3f};  Toffoli-equivalent saving {(t0 - t1) / 4:.4f}')
    if a.out:
        new = (ang.astype(object) + np.round(d).astype(np.int64).astype(object))
        with open(a.out, 'w') as f:
            for r in range(nr):
                f.write(f'{int(new[r]) % (1 << 64)}\n')
        print('wrote', a.out)


if __name__ == '__main__':
    main()
