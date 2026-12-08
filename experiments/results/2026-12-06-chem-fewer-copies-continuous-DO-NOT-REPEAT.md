# DO NOT REPEAT — fewer copies C on the public 9x127 groups: closed (не повторять, уже проверено)

**Verdict:** even before any rounding to b7 words, a continuous refit of the public table with fewer
copies reaches only 16.5 mHa at C=42 and 18.5 mHa at C=40.  Rounding to b7 costs the public
pipeline about 6.6 mHa on top of a 13.4 mHa continuous fit, so C <= 42 cannot pass 20 mHa.  C=44
would gain only +0.4% overall.  Our own b7 rounding is also far from the public one (below).

## Continuous refit (U and w free), GTX 1650, float32

```bash
bash tools/start_public_c_training.sh PUBLIC/submission.npz "46 42 40 36" --kappa 1e-4
```

Start: the public 33.40 chemistry `submission.npz` (`4f814bfe`; its `U` equals the decoded b7
words).  Copies dropped with `middle.py --copies C --copies-order norm` (new option: each group's
copies sorted by `||X_rc||_F`, the weakest faded over 3,000 steps; this keeps the sign structure),
then 20,000 Adam steps, lr 3e-4 -> 1e-6.

| C | error_2 continuous (mHa) | D(w) at the end | Overall if b7-feasible (formula, public loaders) |
| ---: | ---: | ---: | ---: |
| 46 (control) | **13.40** | 0.33 | 33.40 |
| 42 | 16.49 | ~5 | ~33.7 |
| 40 | 18.47 | | 33.82 |
| 36 | 24.43 | 8.0 | 34.11 |

The public table rounds a fit like the C=46 control (13.4) to 20.0 at b7.  In quadrature that is
14.8 mHa of rounding; at C=42 it would give about 22 mHa.

The default `--copies` (rotation of each group's copies into the SVD basis of w) is exact for
error_2, but it mixes the signs of w: D(w) jumped from 0.03 to 353, which would raise lambda_eff by
about 30%.  Each unit of D adds about 0.09% to lambda_eff.

## Our b7 rounding of the C=46 control is not competitive

| Tool | Result |
| --- | --- |
| `quantize.py --brot 7` (default schedule, Adam) | ~50 mHa from stage 0 on (stopped at stage 9) |
| `quantize.py --brot 7 --lbfgs-until 1.0` | 64.77 mHa |
| then `polish_words.py --brot 7`, 1 sweep (13 min) | 63.56 mHa |
| `quantize.py --brot 7`, gentle schedule (1% a stage), Adam 3e-4 | 21.2 at 1% frozen, 27.1 at 16% frozen (stopped) |
| public table (for comparison) | 20.000 |

About 30% of the angles carry nearly all the sensitivity.  The default schedule freezes them all
in stage 0 and the free angles never recover.  `polish_words.py` applies one move per vector per
sweep, about -1.2 mHa a sweep here.

ThemBones' rounding line (`chem_own_round7a.py` -> `r48_chem_q7c_round.py` ->
`chem_wr7_round*.py`, then `r48_chem_q7c_table7.py` / `r50_chem_lbl_table7c.py`) made the milestone
table at 19.9965 mHa with 63 wire relations, about 4 hours on their GPUs.  It is the tool to try
if a new table is ever needed.

## What this leaves for chemistry

A new table at the same shape only pays if its loaders cost less than the public 3,304 a pass
(see [loader calibration](2026-12-05-chem-loader-calibration.md)).  Every chemistry gain now goes
through a loader compiler at least as good as the public one.
