"""Round a DF-THC structure's two-body Givens angles to brot-bit words, progressively.

Plain rounding of the angles adds ~3.5 mHa to error_2 at 10 bits, more than the margin a
compressed factorization has. Instead the angles are rounded in stages (the idea of the
group-compression notebook, ahmedberatozer, reimplemented here in JAX):

1. Angles are taken in the **signed gauge** theta/pi in [-1/2, 1/2): at each Givens edge the
   parent amplitude keeps its sign, so cos(theta) >= 0. The tree then reproduces each vector up
   to a global sign, which `u u^T` does not see, and a 10-bit word's bit 9 equals bit 8.
2. Each stage freezes the not-yet-frozen angles whose rounding should hurt most: the diagonal
   Gauss-Newton curvature of the weighted two-body residual (estimated with random probe
   matrices, E[(d<e, v>/d theta)^2] = sum (de/d theta)^2) times the squared rounding offset.
3. The free angles and the weights w are then refit on epsilon_fro + kappa * D(w) (Adam), so
   they absorb the error of what was frozen. A last stage refits only w. With --lbfgs-until, the
   early stages refit by L-BFGS instead (michaelrustad's hybrid quantization; use --x64 on CPU).

    python notebooks/dfthc-refit/quantize.py STRUCTURE.npz OUT.npz [--brot 10]

OUT.npz holds the two-body `words` (R*B, N-1) and the refit weights `w` (R, B, C).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FCIDUMP, SHIFTS, UPPER_ENERGY  # noqa: E402  (puts the starter kit on sys.path)
import encode  # noqa: E402
import fastfit  # noqa: E402
import onebody  # noqa: E402
from encode import signed_angles  # noqa: E402,F401  (re-exported for adaround.py)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from dfthc import df_thc_sga  # noqa: E402
from dfthc.train_df_thc_sga import Initialize  # noqa: E402

jax.config.update('jax_default_matmul_precision', 'highest')

# Fraction of angles still free after each stage.
FREE = (0.7, 0.5, 0.35, 0.25, 0.17, 0.11, 0.07, 0.045, 0.03, 0.02, 0.012, 0.006, 0.0)




def levels(edges: np.ndarray) -> list[np.ndarray]:
    """Split the ordered edges into runs that touch disjoint orbitals (7 for the log-depth tree)."""
    runs, current, used = [], [], set()
    for t, (p, q) in enumerate(edges):
        if p in used or q in used:
            runs.append(np.array(current))
            current, used = [], set()
        current.append(t)
        used.update((int(p), int(q)))
    return runs + [np.array(current)]


def decode(theta, edges: np.ndarray, n: int):
    """The verifier's Givens tree (reconstruct_u_vectors) in JAX: rows of theta/pi -> vectors.

    Edges within a level act on disjoint orbitals, so each level is one vectorized update.
    """
    c, s = jnp.cos(jnp.pi * theta), jnp.sin(jnp.pi * theta)
    u = jnp.zeros((theta.shape[0], n), theta.dtype).at[:, 0].set(1.0)
    for ts in levels(edges):
        p, q = edges[ts, 0], edges[ts, 1]
        up, uq = u[:, p], u[:, q]
        u = u.at[:, p].set(c[:, ts] * up - s[:, ts] * uq).at[:, q].set(s[:, ts] * up + c[:, ts] * uq)
    return u


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('structure', type=Path, help='npz with U (R, B, N) and W (R, B, C)')
    ap.add_argument('out', type=Path)
    ap.add_argument('--brot', type=int, default=10)
    ap.add_argument('--stage-steps', type=int, default=1500)
    ap.add_argument('--final-steps', type=int, default=4000)
    ap.add_argument('--probes', type=int, default=8)
    ap.add_argument('--lr-theta', type=float, default=1e-3)
    ap.add_argument('--lr-w', type=float, default=3e-4)
    ap.add_argument('--kappa', type=float, default=2e-5)
    ap.add_argument('--free', type=str, help='comma-separated fractions of angles still free after each stage '
                    '(default: FREE); a leading 1.0 is a continuous refit before any rounding')
    ap.add_argument('--fit-steps', type=int, default=6000, help='Adam steps of a stage that freezes nothing')
    ap.add_argument('--smart', action='store_true',
                    help='round each frozen angle up or down by the second-order change, not to nearest')
    ap.add_argument('--lbfgs-until', type=float, default=0.0,
                    help='refit stages with L-BFGS instead of Adam while at most this fraction is frozen '
                         '(michaelrustad: long L-BFGS over the first 10%% recovers what short Adam refits never do)')
    ap.add_argument('--lbfgs-iters', type=int, default=1500)
    ap.add_argument('--lbfgs-host', action='store_true',
                    help="SciPy's L-BFGS-B on the host (the original; ~9 it/s on an A100) instead of optax's on the device")
    ap.add_argument('--x64', action='store_true', help='float64 throughout (with --lbfgs-until, on CPU)')
    ap.add_argument('--resume', type=Path, help='npz of a previous run (words, w): start with every angle frozen at its word')
    ap.add_argument('--cycles', type=int, default=0, help='re-quantization cycles after the schedule: unfreeze the '
                    'angles with the largest estimated regret (g^2/c), refit, round them again, keep if better')
    ap.add_argument('--cycle-frac', type=float, default=0.03, help='fraction of angles unfrozen per cycle')
    ap.add_argument('--cycle-steps', type=int, default=3000, help='Adam steps of a cycle refit')
    ap.add_argument('--ramp', type=float, default=0.0, help='slide the newly frozen angles of a stage linearly onto '
                    'the grid over this fraction of its Adam steps (0: jump at once)')
    ap.add_argument('--ste', type=int, default=0, help='after the schedule: this many Adam steps of quantization-aware '
                    'training (straight-through rounding: the error is always that of the rounded angles; latent '
                    'angles move and a word changes when the push carries its latent angle over half a step)')
    ap.add_argument('--ste-lr', type=float, default=2e-4, help='Adam rate of the latent angles in --ste')
    ap.add_argument('--signs', action='store_true', help='keep every weight column (r, c) of one sign (D(w) = 0, '
                    'as Lambda wants): projected after every Adam step')
    ap.add_argument('--cont-iters', type=int, default=0, help='before the schedule: this many L-BFGS iterations of the '
                    'continuous fit (with --signs through w = sign * v^2, so D stays 0)')
    ap.add_argument('--save-cont', type=Path, help='write the continuous fit (U, W) here after --cont-iters and stop')
    ap.add_argument('--checkpoint', type=Path, help='write the best words and w so far here (after every accepted '
                    '--cycles cycle, every 5,000 --ste steps)')
    ap.add_argument('--edges', type=Path, help='npz/npy with the Givens tree_edges to use (default: the log-depth tree)')
    ap.add_argument('--coded', type=str, help='batches (five-word groups, e.g. "3-14") whose words get a coded low '
                    'bit: on every block of 16 addresses bit 0 is an affine function of the 4 low address bits '
                    '(a first-order Reed-Muller word; SomeJoint\'s idea), so the loaders need no products for it')
    ap.add_argument('--coded2', type=str, help='batches (within --coded) whose words get a second coded bit (bit 1 '
                    'affine per block too). Every angle then stays in the signed gauge during the rounding, since the '
                    'gauge fix at the end would negate words, which flips bit 1 of the odd ones')
    ap.add_argument('--gptq', type=float, default=0.0, help='round the angles picked in each stage by GPTQ: '
                    'sequential nearest rounding (in pick order) with exact error feedback onto the still-free angles '
                    'of the same group, in that group Gauss-Newton model of error_2^2 with its weights eliminated '
                    '(tools/chemquant/gnlib.py, float64 on the host), damped by this times the mean curvature; 0: off')
    ap.add_argument('--gptq-cache', type=Path, default=None, help='directory caching the packed two-body target for --gptq')
    a = ap.parse_args()
    assert not (a.signs and a.lbfgs_until > 0), '--signs is applied in the Adam stages only'
    if a.x64:
        jax.config.update('jax_enable_x64', True)
        df_thc_sga.dtype = jnp.float64

    ref = Initialize(str(FCIDUMP), UPPER_ENERGY)
    if a.x64:
        ref = {k: (jnp.asarray(v, jnp.float64) if hasattr(v, 'dtype') and jnp.issubdtype(v.dtype, jnp.floating)
                   else v) for k, v in ref.items()}
    with np.load(SHIFTS) as z:
        frozen_shift = {k: jnp.asarray(z[k], dtype=df_thc_sga.dtype) for k in ('Hsym_lower', 'H1_I')}
    with np.load(a.structure) as z:
        U, w0 = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
    R, B, N = U.shape
    if a.edges is None:
        edges = encode.log_depth_tree(N)
    else:
        e = np.load(a.edges)
        edges = np.asarray(e['tree_edges'] if hasattr(e, 'files') else e, np.int64)
    scale = float(1 << (a.brot - 1))
    # Angles are not clipped to the signed range: theta and theta + 1 give the same projector, and
    # a few % sit in (1/2 - 1/scale, 1/2), where clipping costs up to twice a rounding step. Each
    # row's words are moved into the signed gauge exactly at the end (onebody.signed_gauge).
    f32 = lambda x: jnp.asarray(x, dtype=df_thc_sga.dtype)  # noqa: E731

    theta0 = signed_angles(U.reshape(-1, N), edges)
    back = np.asarray(decode(jnp.asarray(theta0), edges, N))
    unit = U.reshape(-1, N) / np.linalg.norm(U.reshape(-1, N), axis=1, keepdims=True)
    drift = np.max(np.abs(np.abs(np.sum(back * unit, axis=1)) - 1.0))
    assert drift < 1e-5, f'signed gauge does not reproduce the vectors (|overlap| - 1 = {drift})'

    m = np.where(np.asarray(ref['tril'][0]) == np.asarray(ref['tril'][1]), 1.0, 2.0)
    sqrt_mm = f32(np.sqrt(np.outer(m, m)))  # Compute_H2_norm's multiplicities, as a weight on entries

    def residual(theta, w):
        """Multiplicity-weighted packed residual: its Frobenius norm is epsilon_fro."""
        u = decode(theta, edges, N).reshape(R, B, N)
        H2_sqrt = df_thc_sga.Compute_H2_sqrt(u, w)
        return sqrt_mm * df_thc_sga.Compute_H2_residual_after_symmetry_shift(frozen_shift, ref, H2_sqrt)

    # --signs: every weight column (r, c) keeps one sign (that of its sum in the start), so D(w) = 0 exactly,
    # as in the public tables; w is projected onto it after every Adam step.
    wsign = f32(np.where(w0.sum(axis=1, keepdims=True) < 0, -1.0, 1.0))
    wproj = (lambda w: wsign * jnp.maximum(wsign * w, 0.0)) if a.signs else (lambda w: w)  # noqa: E731

    def d_penalty(w):
        return 0.5 * jnp.sum(jnp.sum(jnp.abs(w), axis=1) ** 2 - jnp.sum(w, axis=1) ** 2)

    def cost(theta, w):
        eps = jnp.sqrt(jnp.sum(residual(theta, w) ** 2))
        return eps + a.kappa * d_penalty(w), eps

    qround = lambda t: np.round(t * scale) / scale  # noqa: E731

    # Coded low bits: words are the rows N.. of the table, so row i has address N + i; block a // 16,
    # position a % 16. AFF lists the 32 affine patterns over the 16 positions. Bit 0 of a word is the
    # parity of round(theta * scale), which onebody.signed_gauge keeps (it adds half a turn or negates).
    ncols = N - 1
    coded_cols = np.zeros(ncols, dtype=bool)
    if a.coded:
        lo, hi = (int(x) for x in a.coded.split('-')) if '-' in a.coded else (int(a.coded),) * 2
        for k in range(lo, hi + 1):
            coded_cols[5 * k:5 * k + 5] = True
        coded_cols = coded_cols[:ncols]
    ccols = np.flatnonzero(coded_cols)
    coded2_cols = np.zeros(ncols, dtype=bool)
    if a.coded2:
        lo, hi = (int(x) for x in a.coded2.split('-')) if '-' in a.coded2 else (int(a.coded2),) * 2
        for k in range(lo, hi + 1):
            coded2_cols[5 * k:5 * k + 5] = True
        coded2_cols = coded2_cols[:ncols]
        assert not np.any(coded2_cols & ~coded_cols), '--coded2 batches must be within --coded'
    ccols2 = np.flatnonzero(coded2_cols)
    two = coded2_cols[ccols]                                             # which coded columns carry two bits
    # With two coded bits the angles stay in the signed gauge [-1/2, 1/2 - 1/scale] throughout (clipped).
    g_lo, g_hi = -0.5, 0.5 - 1.0 / scale
    gauge = (lambda t: jnp.clip(t, g_lo, g_hi)) if len(ccols2) else (lambda t: t)  # noqa: E731
    addr = N + np.arange(R * B)
    blk, pos = addr // 16, addr % 16
    nblocks = int(blk.max()) + 1
    AFF = np.array([[c0 ^ (bin(mask & l).count('1') & 1) for l in range(16)] for c0 in (0, 1) for mask in range(16)],
                   dtype=np.float64)                                      # (32, 16)
    pattern = np.zeros((nblocks, len(ccols)), dtype=np.int64)            # chosen affine pattern per block, column
    pattern2 = np.zeros((nblocks, len(ccols)), dtype=np.int64)           # the same for bit 1 (two-bit columns)
    locked = np.zeros((nblocks, len(ccols)), dtype=bool)                 # fixed once an angle of it froze
    AFFI = AFF.astype(np.int64)
    RES = AFFI[:, None, :] + 2 * AFFI[None, :, :]                       # (32, 32, 16): residue mod 4 per pattern pair

    def into_gauge(v, m):
        """Coded words (in steps) kept inside the signed range by whole code periods m (gauge mode only)."""
        if not len(ccols2):
            return v
        v = np.where(v > scale / 2 - 1, v - m, v)
        return np.where(v < -scale / 2, v + m, v)

    def residue_round(t, r):
        """Nearest value to t (in steps) whose integer is r mod 4."""
        lo = np.floor(t)
        lo = lo - np.mod(lo - r, 4)
        hi = lo + 4
        return np.where(t - lo <= hi - t, lo, hi)

    def parity_round(t, par):
        """Nearest value to t (in steps) whose integer has parity par (0/1)."""
        lo = np.floor(t)
        lo = np.where((lo % 2) != par, lo - 1, lo)
        hi = lo + 2
        return np.where(t - lo <= hi - t, lo, hi)

    def coded_round(theta_now, c):
        """Rounded words for every angle: nearest, except coded columns follow their block's affine pattern
        (chosen to minimize the curvature-weighted squared rounding offset, until the block is locked)."""
        q = qround(theta_now)
        if len(ccols) == 0:
            return q
        t = theta_now[:, ccols] * scale
        cc = c[:, ccols]
        d = [parity_round(t, par) - t for par in (0, 1)]
        W = [np.zeros((nblocks, 16, len(ccols))) for _ in range(2)]
        for par in (0, 1):
            W[par][blk, pos] = cc * d[par] ** 2
        costs = np.einsum('pl,blc->bpc', AFF, W[1]) + np.einsum('pl,blc->bpc', 1.0 - AFF, W[0])
        best = np.argmin(costs, axis=1)
        pattern[:] = np.where(locked, pattern, best)
        par = AFF[pattern[blk, :], pos[:, None]]                       # (rows, ncoded)
        q[:, ccols] = into_gauge(parity_round(t, par), 2) / scale
        if two.any():  # two-bit columns: bits 0 and 1 chosen together (residue mod 4 per block pattern pair)
            t2, cc2 = t[:, two], cc[:, two]
            W4 = np.zeros((4, nblocks, 16, int(two.sum())))
            for r in range(4):
                W4[r][blk, pos] = cc2 * (residue_round(t2, r) - t2) ** 2
            cost2 = sum(np.einsum('pql,blc->bpqc', (RES == r).astype(np.float64), W4[r]) for r in range(4))
            flat = cost2.reshape(nblocks, 32 * 32, -1).argmin(axis=1)
            p0, p1 = flat // 32, flat % 32
            l2 = locked[:, two]
            pattern[:, two] = np.where(l2, pattern[:, two], p0)
            pattern2[:, two] = np.where(l2, pattern2[:, two], p1)
            res = AFFI[pattern[blk][:, two], pos[:, None]] + 2 * AFFI[pattern2[blk][:, two], pos[:, None]]
            q[:, ccols[two]] = into_gauge(residue_round(t2, res), 4) / scale
        return q

    @jax.jit
    def curvature(theta, w, key):
        """Estimate diag(J^T J) of the weighted residual w.r.t. theta with random probes."""
        _, vjp = jax.vjp(lambda th: residual(th, w), theta)

        def one(k):
            v = jax.random.normal(k, sqrt_mm.shape, dtype=df_thc_sga.dtype)
            return vjp(v)[0] ** 2
        return jnp.mean(jax.vmap(one)(jax.random.split(key, a.probes)), axis=0)

    half_sq = jax.jit(jax.grad(lambda th, w: 0.5 * jnp.sum(residual(th, w) ** 2)))  # J^T e

    def choose(theta_now, w, key):
        """Per-angle rounding and its estimated harm. With --smart, pick floor or ceil to minimize
        the second-order change of |e|^2, 2 g d + c d^2 (g = J^T e, c ~ diag J^T J); else nearest."""
        c = np.asarray(curvature(f32(theta_now), w, key), np.float64)
        if not a.smart or len(ccols):
            q = coded_round(theta_now, c)
            return q, c * (q - theta) ** 2
        g = np.asarray(half_sq(f32(theta_now), w), np.float64)
        lo_q, hi_q = np.floor(theta * scale) / scale, np.ceil(theta * scale) / scale
        harm = [2 * g * (q - theta) + c * (q - theta) ** 2 for q in (lo_q, hi_q)]
        q = np.where(harm[0] <= harm[1], lo_q, hi_q)
        return q, np.minimum(harm[0], harm[1])

    def lbfgs_stage(theta, w, fmask, fq):
        """Refit the free angles and w by L-BFGS (frozen angles get zero gradient through the mask): optax's
        L-BFGS on the device (fastfit.lbfgs, jitted chunks, no host round trips), or with --lbfgs-host SciPy's
        L-BFGS-B driving the device objective from the host (the original; ~9 it/s on an A100, 4 on this CPU)."""
        vg = jax.jit(jax.value_and_grad(
            lambda th, ww: cost(fmask * fq + (1.0 - fmask) * th, ww), argnums=(0, 1), has_aux=True))
        (_, start), _ = vg(f32(theta), f32(w))
        if a.lbfgs_host:
            from scipy.optimize import minimize
            n = theta.size
            shape_w = tuple(w.shape)

            def fun(x):
                (v, _), (gt, gw) = vg(f32(x[:n].reshape(theta.shape)), f32(x[n:].reshape(shape_w)))
                return float(v), np.concatenate([np.asarray(gt, np.float64).ravel(), np.asarray(gw, np.float64).ravel()])

            res = minimize(fun, np.concatenate([np.asarray(theta, np.float64).ravel(), np.asarray(w, np.float64).ravel()]),
                           jac=True, method='L-BFGS-B', options={'maxiter': a.lbfgs_iters, 'maxfun': 2 * a.lbfgs_iters,
                                                                 'maxcor': 30, 'ftol': 1e-15, 'gtol': 1e-12})
            theta, w = np.asarray(gauge(res.x[:n].reshape(theta.shape)), np.float64), f32(res.x[n:].reshape(shape_w))
        else:
            th, w = fastfit.lbfgs(lambda p: cost(fmask * fq + (1.0 - fmask) * gauge(p[0]), p[1])[0],
                                  (f32(theta), f32(w)), a.lbfgs_iters)
            theta = np.asarray(gauge(th), np.float64)
        (_, eps), _ = vg(f32(theta), w)
        return theta, w, float(start), float(eps)

    def adam_stage(theta, w, frozen, qvals, steps, ramp_from=None):
        """Adam refit of the free angles and w; returns (theta, w, error after the freeze, best error).
        With ramp_from (and --ramp), the frozen angles start there and slide linearly onto qvals over the first
        --ramp fraction of the steps; only steps with every frozen angle on its grid value count as `best`."""
        fmask, fq = f32(frozen), f32(qvals)
        rdelta = f32(np.zeros_like(qvals) if ramp_from is None else np.asarray(ramp_from) - np.asarray(qvals))
        nramp = int(a.ramp * steps) if ramp_from is not None else 0
        train_theta = not frozen.all()
        sched = lambda lr: optax.exponential_decay(lr, max(steps, 1), 0.2)  # noqa: E731
        opt = optax.multi_transform({'theta': optax.adam(sched(a.lr_theta)) if train_theta else optax.set_to_zero(),
                                     'w': optax.adam(sched(a.lr_w))}, {'theta': 'theta', 'w': 'w'})
        params = {'theta': f32(theta), 'w': w}
        state = opt.init(params)

        @jax.jit
        def step(params, state, alpha):
            def loss(pp):
                th = fmask * (fq + (1.0 - alpha) * rdelta) + (1.0 - fmask) * pp['theta']
                return cost(th, pp['w'])
            (value, eps), g = jax.value_and_grad(loss, has_aux=True)(params)
            upd, state = opt.update(g, state, params)
            params = optax.apply_updates(params, upd)
            params = {'theta': gauge(params['theta']), 'w': wproj(params['w'])}
            return params, state, value, eps

        best = (np.inf, params, np.nan)
        for i in range(steps + 1):
            alpha = min(1.0, i / nramp) if nramp else 1.0
            new, state_new, value, eps = step(params, state, jnp.asarray(alpha, df_thc_sga.dtype))
            if i == 0:
                start = float(eps)  # right after this stage's freeze (before the ramp, if any), before any refit
            if alpha >= 1.0 and float(value) < best[0]:
                best = (float(value), params, float(eps))  # value and eps are those of `params`
            if i == steps:
                break
            params, state = new, state_new
        return np.asarray(best[1]['theta'], np.float64), best[1]['w'], start, best[2]

    if a.gptq > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'chemquant'))
        import gnlib  # noqa: E402
        import scipy.linalg as sla  # noqa: E402
        from paths import DATA  # noqa: E402
        gl_target = gnlib.load_target(str(DATA / 'verifiers'), str(a.gptq_cache) if a.gptq_cache else None)

    def gptq_stage(theta_now, w_np, frozen_now, pick):
        """GPTQ rounding of the picked angles (flat indices, in pick order), group by group: each picked angle is
        rounded to the nearest grid value after the feedback of the ones before it; the group's other free angles
        take the feedback too.  Returns theta with the picked angles on the grid and the free ones moved."""
        t_g = time.time()
        th = np.array(theta_now, np.float64)
        prob = gnlib.Problem(gl_target, th, w_np, edges)
        prow, pcol = np.unravel_index(pick, th.shape)
        grp = prow // B
        moved = 0.0
        for r in range(R):
            sel = np.flatnonzero(grp == r)
            if not len(sel):
                continue
            loc_pick = (prow[sel] - r * B) * (N - 1) + pcol[sel]          # in pick order
            Ht, _, _ = gnlib.group_model(prob, th, w_np, r)
            fr = frozen_now[r * B:(r + 1) * B].ravel()
            rest = np.setdiff1d(np.flatnonzero(~fr), loc_pick)
            sub = np.concatenate([loc_pick, rest])
            lam = a.gptq * float(np.mean(np.diag(Ht)[sub]))
            k = len(loc_pick)
            # eliminate the rest (free, not picked): Babai on the picked angles in the Schur complement, then the
            # rest at its conditional optimum -- the same as GPTQ over [picked, rest] stopped after the picked ones
            Hpp = Ht[np.ix_(loc_pick, loc_pick)] + lam * np.eye(k)
            x = th[r * B:(r + 1) * B].ravel().copy()
            xp0 = x[loc_pick].copy()
            if len(rest):
                Hff = Ht[np.ix_(rest, rest)]
                Hff[np.diag_indices(len(rest))] += lam
                Hfp = Ht[np.ix_(rest, loc_pick)]
                del Ht
                cf = sla.cho_factor(Hff, lower=True, check_finite=False)
                del Hff
                Z = sla.cho_solve(cf, Hfp, check_finite=False)          # Hff^-1 Hfp
                del cf
                Hpp -= Hfp.T @ Z
                del Hfp
            else:
                del Ht
            Sinv = sla.inv(0.5 * (Hpp + Hpp.T), check_finite=False)
            Uc = sla.cholesky(0.5 * (Sinv + Sinv.T), lower=False, check_finite=False)
            xs = xp0.copy()
            for i in range(k):
                v = np.round(xs[i] * scale) / scale
                e = (xs[i] - v) / Uc[i, i]
                xs[i:] -= e * Uc[i, i:]
                xs[i] = v
            x[loc_pick] = xs
            if len(rest):
                dx = Z @ (xs - xp0)
                x[rest] -= dx
                moved = max(moved, float(np.max(np.abs(dx))) * scale)
            th[r * B:(r + 1) * B] = x.reshape(B, N - 1)
        print(f'  gptq: {len(pick)} angles in {len(set(grp.tolist()))} groups, free angles moved up to {moved:.2f} '
              f'steps ({time.time() - t_g:.0f} s)', flush=True)
        return th

    theta, w = np.asarray(gauge(theta0.copy()), np.float64), wproj(f32(w0))
    if a.cont_iters:
        wmap = (lambda v: wsign * v * v) if a.signs else (lambda v: v)  # noqa: E731
        v0 = np.sqrt(np.abs(np.asarray(w))) if a.signs else np.asarray(w)
        (_, e0) = cost(f32(theta), w)
        t_c = time.time()

        def report(done, p):
            ee = cost(p[0], wmap(p[1]))[1]
            print(f'continuous L-BFGS {done:6d}: error_2 {1e3 * float(ee):7.3f} mHa  D {float(d_penalty(wmap(p[1]))):6.3f}  '
                  f'({time.time() - t_c:.0f} s)', flush=True)
        th, v = fastfit.lbfgs(lambda p: cost(p[0], wmap(p[1]))[0], (f32(theta), f32(v0)), a.cont_iters, report=report)
        theta, w = np.asarray(gauge(th), np.float64), wmap(v)
        print(f'continuous fit: error_2 {1e3 * float(e0):.3f} -> {1e3 * float(cost(f32(theta), w)[1]):.3f} mHa', flush=True)
        if a.save_cont is not None:
            Uc = np.asarray(decode(f32(theta), edges, N), np.float64).reshape(R, B, N)
            np.savez(a.save_cont, U=Uc, W=np.asarray(w, np.float64), tree_edges=edges)
            print('saved', a.save_cont)
            return
    frozen = np.zeros(theta.shape, dtype=bool)
    qvals = np.zeros_like(theta)
    key = jax.random.key(0)
    t0 = time.time()
    schedule = tuple(float(x) for x in a.free.split(',')) if a.free else FREE
    if a.resume is not None:
        with np.load(a.resume) as zr:
            rw = np.asarray(zr['words'], np.int64)
            w = f32(zr['w'])
        k = np.where(rw >= (1 << (a.brot - 1)), rw - (1 << a.brot), rw)       # words as signed steps
        qvals = k / scale
        theta = qvals.copy()
        frozen[:] = True
        schedule = ()
    for stage, free in enumerate(schedule + (None,)):
        if free is not None:
            need = int(round((1.0 - free) * theta.size)) - int(frozen.sum())
            stage_new = None
            if need > 0:
                key, sub = jax.random.split(key)
                theta_before = np.where(frozen, qvals, theta)
                q, impact = choose(theta_before, w, sub)
                impact[frozen] = -np.inf
                pick = np.argsort(-impact, axis=None)[:need]
                if a.gptq > 0:
                    assert not len(ccols), '--gptq is not implemented for coded columns'
                    theta = gptq_stage(theta_before, np.asarray(w, np.float64), frozen, pick)
                    q = theta
                frozen.flat[pick] = True
                qvals.flat[pick] = q.flat[pick]
                stage_new = pick
                if len(ccols):  # a frozen coded angle fixes its block's pattern
                    rows, cols = np.unravel_index(pick, theta.shape)
                    col_index = {int(col): i for i, col in enumerate(ccols)}
                    for row, col in zip(rows, cols):
                        if coded_cols[col]:
                            locked[blk[row], col_index[int(col)]] = True
        steps = a.final_steps if free is None else a.fit_steps if free >= 1.0 else a.stage_steps
        fmask, fq = f32(frozen), f32(qvals)
        train_theta = not frozen.all()
        if free is not None and a.lbfgs_until > 0 and frozen.mean() <= a.lbfgs_until:
            theta, w, start, eps = lbfgs_stage(theta, w, fmask, fq)
            print(f'stage {stage:2d}: frozen {frozen.mean():.4f}  error_2 {1e3 * start:7.3f} -> {1e3 * eps:7.3f} mHa  '
                  f'D {float(d_penalty(w)):7.2f}  L-BFGS ({time.time() - t0:.0f} s)', flush=True)
            continue
        ramp_from = np.where(frozen, qvals, theta) if a.ramp > 0 and free is not None else None
        if ramp_from is not None and stage_new is not None:
            ramp_from.flat[stage_new] = theta_before.flat[stage_new]
        theta, w, start, best_eps = adam_stage(theta, w, frozen, qvals, steps, ramp_from)
        print(f'stage {stage:2d}: frozen {frozen.mean():.4f}  error_2 {1e3 * start:7.3f} -> {1e3 * best_eps:7.3f} mHa  '
              f'D {float(d_penalty(w)):7.2f}  ({time.time() - t0:.0f} s)', flush=True)

    if a.cycles:
        assert not len(ccols), 'cycles are not implemented for coded columns'
        theta_now = np.where(frozen, qvals, theta)
        cur_w = w
        _, cur = adam_stage(theta_now, cur_w, np.ones_like(frozen), theta_now, 1)[2:]
        rng = np.random.default_rng(1)
        for cyc_i in range(a.cycles):
            key, sub = jax.random.split(key)
            c = np.asarray(curvature(f32(theta_now), cur_w, sub), np.float64)
            g = np.asarray(half_sq(f32(theta_now), cur_w), np.float64)
            regret = g ** 2 / (c + 1e-12 * c.mean()) * rng.lognormal(0.0, 0.5, size=g.shape)
            pick = np.argsort(-regret, axis=None)[:int(a.cycle_frac * theta.size)]
            fr = np.ones_like(frozen); fr.flat[pick] = False
            th1, w1, _, e1 = adam_stage(theta_now, cur_w, fr, theta_now, a.cycle_steps)
            # re-freeze the picked angles in halves (largest estimated harm first), refitting the rest in between
            th2, w2, qv = th1, w1, theta_now.copy()
            left = np.array(pick)
            while len(left):
                theta = th2
                key, sub = jax.random.split(key)
                q, harm = choose(th2, w2, sub)
                take = left if len(left) <= max(8, len(pick) // 4) else left[np.argsort(-harm.flat[left])[:len(left) // 2]]
                qv.flat[take] = q.flat[take]
                fr.flat[take] = True
                left = np.setdiff1d(left, take)
                th2, w2, _, e2 = adam_stage(np.where(fr, qv, th2), w2, fr, qv, a.cycle_steps // 2)
            th2 = qv
            ok = e2 < cur - 1e-9
            print(f'cycle {cyc_i:3d}: {len(pick)} angles  continuous {1e3 * e1:7.3f}  re-rounded {1e3 * e2:7.3f}  '
                  f'{"ACCEPT" if ok else "reject"}  best {1e3 * min(cur, e2):7.3f} mHa  ({time.time() - t0:.0f} s)', flush=True)
            if ok:
                theta_now, cur_w, cur = th2, w2, e2
                if a.checkpoint is not None:
                    rawc = np.mod(np.round(theta_now * scale).astype(np.int64), 1 << a.brot)
                    np.savez(a.checkpoint, words=onebody.signed_gauge(rawc, edges, a.brot), w=np.asarray(cur_w, np.float64),
                             brot=a.brot, tree_edges=edges, error_2=cur)
        qvals, theta, w = theta_now, theta_now, cur_w
        frozen[:] = True
    if a.ste:
        assert not len(ccols), '--ste is not implemented for coded columns'
        start_q = np.where(frozen, qvals, qround(theta))
        qfun = lambda th: th + jax.lax.stop_gradient(jnp.round(th * scale) / scale - th)  # noqa: E731
        opt = optax.multi_transform({'theta': optax.adam(a.ste_lr), 'w': optax.adam(a.lr_w)}, {'theta': 'theta', 'w': 'w'})
        params = {'theta': f32(start_q), 'w': w}
        state = opt.init(params)

        @jax.jit
        def ste_step(params, state):
            (value, eps), g = jax.value_and_grad(lambda pp: cost(qfun(pp['theta']), pp['w']), has_aux=True)(params)
            upd, state = opt.update(g, state, params)
            return optax.apply_updates(params, upd), state, value, eps

        best = (np.inf, params, np.nan)
        for i in range(a.ste + 1):
            new, state_new, value, eps = ste_step(params, state)
            if float(value) < best[0]:
                best = (float(value), params, float(eps))
            if i % 1000 == 0 or i == a.ste:
                moved = int(np.sum(np.round(np.asarray(params['theta'], np.float64) * scale) != np.round(start_q * scale)))
                print(f'ste {i:6d}: error_2 {1e3 * float(eps):7.3f}  best {1e3 * best[2]:7.3f} mHa  words moved {moved}  '
                      f'D {float(d_penalty(params["w"])):6.2f}  ({time.time() - t0:.0f} s)', flush=True)
                if a.checkpoint is not None and i % 5000 == 0 and i:
                    thb = qround(np.asarray(best[1]['theta'], np.float64))
                    rawc = np.mod(np.round(thb * scale).astype(np.int64), 1 << a.brot)
                    np.savez(a.checkpoint, words=onebody.signed_gauge(rawc, edges, a.brot),
                             w=np.asarray(best[1]['w'], np.float64), brot=a.brot, tree_edges=edges, error_2=best[2])
            if i == a.ste:
                break
            params, state = new, state_new
        theta = qround(np.asarray(best[1]['theta'], np.float64))
        w = best[1]['w']
        qvals, frozen[:] = theta.copy(), True
        if a.final_steps:
            theta, w, start, best_eps = adam_stage(theta, w, frozen, qvals, a.final_steps)
            print(f'ste w refit: error_2 {1e3 * start:7.3f} -> {1e3 * best_eps:7.3f} mHa  D {float(d_penalty(w)):6.2f}', flush=True)
    final = np.where(frozen, qvals, qround(theta))
    assert not len(ccols) or frozen.all(), 'coded rounding needs a schedule that ends at 0.0'
    raw = np.mod(np.round(final * scale).astype(np.int64), 1 << a.brot)
    words = onebody.signed_gauge(raw, edges, a.brot)
    if len(ccols):  # every coded column's bit 0 is affine on every block, and the loaders' deltas are too
        bits = words[:, ccols] & 1
        for i, col in enumerate(ccols):
            for b in range(nblocks):
                rows = np.flatnonzero(blk == b)
                assert np.array_equal(bits[rows, i], AFF[pattern[b, i], pos[rows]].astype(np.int64)), (b, col)
        batches = sorted({int(col) // 5 for col in ccols})
        circuits = [k for k in batches if k == 0 or k - 1 in batches]
        print(f'coded bit 0 in batches {batches}: affine deltas in circuits {circuits} ({len(ccols)} word columns)')
    if len(ccols2):
        assert np.array_equal(words, raw), 'the gauge fix moved a word although every angle was kept in the gauge'
        bits = (words[:, ccols] >> 1) & 1
        for i in np.flatnonzero(two):
            for b in range(nblocks):
                rows = np.flatnonzero(blk == b)
                assert np.array_equal(bits[rows, i], AFFI[pattern2[b, i], pos[rows]]), ('bit 1', b, ccols[i])
        batches = sorted({int(col) // 5 for col in ccols2})
        circuits = [k for k in batches if k == 0 or k - 1 in batches]
        print(f'coded bit 1 in batches {batches}: affine deltas in circuits {circuits} ({len(ccols2)} word columns)')
    drift = np.abs(np.abs(np.sum(encode.decode(raw, edges, a.brot) * encode.decode(words, edges, a.brot), axis=1)) - 1)
    assert drift.max() < 1e-9, 'gauge conversion changed a vector'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, words=words, w=np.asarray(w, np.float64), brot=a.brot, coded=ccols, coded2=ccols2, tree_edges=edges)
    print('saved', a.out)


if __name__ == '__main__':
    main()
