"""Gate 1 (brot 6 rounding): group 0 of the 9x127x45 continuous fit, Gauss-Newton model with the group's weights
eliminated (gnlib.group_model).  Baseline: damped GPTQ (our best, -29% vs staged).  New: tabu search over +-1-step
moves on the same damped model, started from GPTQ, inside a trust region.  Then the exact check: group 0 frozen on
the grid, everything else refit by L-BFGS (1000 it), loss over the continuous baseline (13.5567 mHa, same inputs).
Success (needed for brot 6): true loss <= 80 mHa^2 (3.6x below GPTQ); continue >= 2x; stop < 1.5x."""
import sys, time
import numpy as np
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/tools/chemquant')
import gnlib as gl

VER = '/mnt/c/Users/user/Downloads/google-verifiable-quantum-circuit-compilation/verifiers'
SP = '/mnt/c/Users/user/AppData/Local/Temp/claude/171a464db663013f/c4200997-bfe8-4def-bdba-ef383ad6daed/scratchpad/chemq'
FIT = '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/optimizer/runs/public_b/9x127x45.npz'
EDG = SP + '/pub33625/dfthcsos/submission.npz'
BROT = int(sys.argv[1]) if len(sys.argv) > 1 else 6
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 150000
FC = 13.5567 ** 2                      # continuous baseline after the same 1000-it refit (gp_g0.log)
t0 = time.time()
log = lambda m: print(f'[{time.time() - t0:7.1f}s] {m}', flush=True)

Tp = gl.load_target(VER, SP)
with np.load(FIT) as z:
    U = np.asarray(z['U'], np.float64); w0 = np.asarray(z['W'], np.float64)
with np.load(EDG) as z:
    edges = np.asarray(z['tree_edges'], np.int64)
R, B, _ = U.shape
theta0 = gl.signed_angles(U.reshape(R * B, gl.N), edges)
prob = gl.Problem(Tp, theta0, w0, edges)
scale = float(1 << (BROT - 1)); h = 1.0 / scale
g = 0; rows = slice(g * B, (g + 1) * B)
frozen_g = np.zeros_like(theta0, dtype=bool); frozen_g[rows] = True
x0 = theta0[rows].ravel().copy()
Ht, gt, _ = gl.group_model(prob, theta0, w0, g)
md = float(np.mean(np.diag(Ht)))
order = np.argsort(-np.diag(Ht))
log(f'brot {BROT}: group model built, n {len(x0)}, mean diag {md:.3e}')


def mloss(Hm, x):
    d = x - x0
    return float(d @ (Hm @ d))


def tabu(Hm, z, iters, tenure, maxsteps):
    n = len(z); dg = np.diag(Hm).copy()
    r = Hm @ (z - x0); cur = float((z - x0) @ r); best = cur; bz = z.copy()
    until = np.zeros(n, np.int64); lo = x0 - maxsteps * h; hi = x0 + maxsteps * h
    hh = h * h
    for it in range(iters):
        dp = 2 * h * r + hh * dg
        dm = -2 * h * r + hh * dg
        dp[z + h > hi] = np.inf
        dm[z - h < lo] = np.inf
        tb = until > it
        dp[tb & (cur + dp >= best)] = np.inf
        dm[tb & (cur + dm >= best)] = np.inf
        ip = int(np.argmin(dp)); im = int(np.argmin(dm))
        i, s, dl = (ip, 1.0, dp[ip]) if dp[ip] <= dm[im] else (im, -1.0, dm[im])
        if not np.isfinite(dl):
            break
        z[i] += s * h; r += (s * h) * Hm[i]; cur += dl; until[i] = it + tenure
        if cur < best:
            best = cur; bz = z.copy()
    return bz


def true_loss(name, xg):
    th = theta0.copy(); th[rows] = xg.reshape(B, gl.NA)
    _, _, f = prob.refit(th, w0, frozen_g, 1000, None, '')
    log(f'RESULT {name}: max move {np.abs(xg - x0).max() / h:.2f} steps; refit {1e3 * np.sqrt(f):.4f} mHa; '
        f'loss over continuous {gl.MHA2 * f - FC:.1f} mHa^2')


cands = {}
nearest = np.round(x0 * scale) / scale
log(f'model loss (undamped) nearest {gl.MHA2 * mloss(Ht, nearest):.1f}')
for damp in (0.01, 0.003):
    xg = gl.gptq(Ht, x0, scale, order, damp=damp * md)
    log(f'GPTQ damp {damp}: model loss undamped {gl.MHA2 * mloss(Ht, xg):.1f}')
    cands[f'gptq{damp}'] = xg
    Ht[np.diag_indices_from(Ht)] += damp * md
    for ten in (60, 400):
        xt = tabu(Ht, xg.copy(), ITERS, ten, 3.0)
        Ht[np.diag_indices_from(Ht)] -= damp * md
        log(f'  tabu (tenure {ten}) from it: model loss undamped {gl.MHA2 * mloss(Ht, xt):.1f}, '
            f'undamped gain over GPTQ {gl.MHA2 * (mloss(Ht, xg) - mloss(Ht, xt)):.1f}, moved {np.sum(xt != xg)}')
        cands[f'tabu{damp}_{ten}'] = xt
        Ht[np.diag_indices_from(Ht)] += damp * md
    Ht[np.diag_indices_from(Ht)] -= damp * md
best_tabu = min((k for k in cands if k.startswith('tabu')), key=lambda k: mloss(Ht, cands[k]))
del Ht
true_loss('gptq0.01', cands['gptq0.01'])
true_loss(best_tabu, cands[best_tabu])
