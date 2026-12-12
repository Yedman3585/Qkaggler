"""Drive ThemBones' g8 generator (copied, unmodified) at a chosen root split m; a_top is extended for m = 6 by a
command-line base.  Prints theta range, per-stage Toffolis / peaks, U range, and the phase margin with ideal angles.
usage: g8drive.py SRC_DIR NSAMP CFG_JSON [BASE_FOR_M6]"""
import json
import sys

import numpy as np

src, nsamp, cfgj = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sys.path.insert(0, src)
import invsqrt_fc_g8 as g8   # noqa: E402

extra = {6: int(sys.argv[4])} if len(sys.argv) > 4 else {}
orig = g8.a_top
def a_top(cfg):
    if cfg["m"] in extra:
        return extra[cfg["m"]] - (5 - int(cfg.get("F1", 5)))
    return orig(cfg)
g8.a_top = a_top

cfg = dict(g8.CFG)
cfg.update(json.loads(cfgj))
m = cfg["m"]
# theta range on all inputs (first-order: (delta << F1) / d)
xa = np.arange(1, g8.MAX_X + 1, dtype=np.int64)
n, k, Q, d, delta = g8.ref_chain(xa, m)
th = (delta << cfg["F1"]) / d
print(f"m={m}: Q {Q.min()}..{Q.max()}  d {d.min()}..{d.max()}  delta {delta.min()}..{delta.max()}  "
      f"theta {th.min():.1f}..{th.max():.1f} (log2 max {np.log2(np.abs(th).max()):.2f})  a_top {g8.a_top(cfg)}")
eps = delta / (n - delta)
print(f"  eps = delta/s^2 range {eps.min():.3e}..{eps.max():.3e} (log2 max {np.log2(np.abs(eps).max()):.2f}); "
      f"cubic term 5/16 eps^3 max {np.log2(5 / 16 * np.abs(eps).max() ** 3):.1f} (log2, relative)")
del xa, n, k, Q, d, delta, th, eps
x = g8.sample_x(nsamp)
o = g8.full_check(x, cfg)
c = o["c"]
print(f"  full: toffolis {c.toffolis()} peak {c.peak} wires {c.next}")
print("  per stage:", c.stage_counts(), " peaks:", getattr(c, "stage_peaks", None))
err, tol = o["err"], o["tol"]
rel = err / tol
print(f"  U range {o['U_range']} in range {o['U_in_range']}  Y ok {o['Y_ok']} (bad {o['Y_bad']})  x ok {o['x_ok']}  "
      f"anc ok {o['anc_ok']}  sign ok {o['sign_ok']}")
print(f"  margin (ideal angles) {o['margin']:.4g}  |err|/tol max {np.abs(rel).max():.3f}  "
      f"fails {(np.abs(err) > tol).sum()} of {len(x)}")
