# 10 December: our own chemistry table pipeline — quantization from scratch (closed)

The user's direction: build our own pipeline instead of patching public tables.  Step 1 is the gate: can we turn our own
continuous factorization into 7-bit words at <= 20 mHa error_2, as the public table (`738527f3`, 20.0 mHa at 9x127x45, with
50 of 75 word columns LSB-coded) does?

Start: our continuous 9x127x45 fit `optimizer/runs/public_b/9x127x45.npz` (13.67 mHa, D 4.75), in the public table's
`tree_edges`.  That fit is a continuous relaxation of the public words, which matters (see "Our start inherits the
public lattice" below).

## Results (error_2 after the w refit, two-body only, no coding constraints yet)

| Method | error_2 (mHa) |
| --- | ---: |
| nearest rounding, w fixed | 223.1 |
| nearest rounding + w refit | 117.6 |
| + own exact descent, 7 sweeps of +-1 moves (`tools/chemquant/descent.py`) | 42.0 (still -1.2 a sweep) |
| staged quantization, default schedule (13 stages, 1,500 Adam steps) | 32.3 |
| ... + own descent, 2 sweeps | 31.7 (stalled) |
| gentle schedule (5% steps first), `--smart`, L-BFGS (optax, f32) while <= 30% frozen | 24.5 |
| ... + own descent, 1 sweep | 24.47 (stalled) |
| gentle schedule (3% first), `--smart`, Adam only, 6,000 steps a stage | 21.9 |
| re-quantization cycles on top (unfreeze 1-3% by regret g^2/c, refit, re-round) | all rejected (22.1-22.9) |
| ... + own descent with pair moves (two words of one vector, from the 16 best singles) | 21.82 (0 pairs accepted) |
| **finer schedule (1, 2, 3, 5, 7, 10, 15, ... %), Adam only, 10,000 steps a stage (19 stages)** | **21.39** |

The 10,000-step run, stage by stage (frozen % -> mHa): 1 -> 14.40, 2 -> 14.84, 3 -> 15.31, 5 -> 16.28, 7 -> 17.05,
10 -> 18.06, 15 -> 19.17, 20 -> 19.89, 30 -> 20.68, 50 -> 21.14, 80 -> 21.43, 100 -> 21.48, w refit 21.39.
In squared error, 0-10% frozen adds 139 mHa^2, 10-20% adds 69, 20-100% adds 66: the first tenth is the battleground.

* The staged quantizer is the lever.  L-BFGS in float32 on the GPU stalls; Adam with more steps is much better (at 30% frozen
  23.7 vs 26.9).  Most of the loss happens in the first 20% of freezing (13.7 -> 15.6 at 3%, 18.3 at 10%, 20.4 at 20%).
* Once the staged run ends, single-word moves gain almost nothing (the words are a local optimum for +-1 moves).
* Re-rounding an unfrozen subset is consistently worse than the existing rounding: rejected.

Single-stage probes (freeze 3% from the continuous fit at once):

| Refit | error_2 (mHa) |
| --- | ---: |
| Adam lr 1e-3, 6,000 steps | 15.57 |
| Adam lr 3e-3, 10,000 steps | 15.58 |
| L-BFGS (optax) float64 on CPU, 1,600 iterations | 18.04 |
| (for comparison: 1% -> 2% -> 3% in three 10,000-step stages) | 15.31 |

L-BFGS is worse even in float64: it is not a precision problem, it stops in a nearby minimum.  The step size does not
matter; the gradualness of the freezing does.

More probes that did not help:

* `--ramp 0.5` (newly frozen angles slide onto the grid over half the stage while the rest refit): 1% 14.43, 2% 14.86
  against 14.40 and 14.84 with the jump.  The path does not matter, only the end point.
* `--ste` (straight-through quantization-aware training from the 21.39 words, Adam on latent angles): at lr 2e-4
  16,901 words moved in 1,000 steps and error_2 went to 166 mHa; at lr 1e-5 1,685 words moved and 41.7 mHa.  Adam
  moves every latent angle by about lr a step whatever its gradient, so words flip en masse and uncoordinated; best
  stayed at the start (21.34).

## The comparison with the public table was not fair: D(w) = 0 there

D(w) = 1/2 sum_(r,c) ((sum_b |w_rbc|)^2 - (sum_b w_rbc)^2) is zero exactly when every weight column (r, c) has one
sign.  Lambda contains 1/4 sum (|w_B| + sum_b |w_b|)^2, so mixed signs raise Lambda and lambda_eff
(d lambda_eff / d Lambda = E_gap / lambda_eff = 0.084).

| Table | D | sum abs(w) | negative w |
| --- | ---: | ---: | ---: |
| public `738527f3` | **0.000** | 437.6 | 40.7% |
| our continuous 9x127x45 | 4.75 | 441.1 | 51.2% |
| our 21.9 words | 5.51 | 433.5 | 50.7% |
| our 21.39 words | 6.39 | 427.8 | 50.7% |

The public table reaches 20.0 mHa with sign-consistent columns, 50 of 75 word columns LSB-coded, and lambda_eff at its
floor (46.86).  Ours reaches 21.39 with none of these constraints.  If D is about the Lambda excess, D = 6.4 costs
about +0.5 in lambda_eff (+1.1% chemistry cost, about -0.12 overall).  The fair step-1 target is error_2 well under
20 mHa with D = 0, so that the AL refit has budget to spend on lambda_eff.

## D = 0 is cheap

`quantize.py --signs` fixes each column's sign (that of its sum in the start) and projects w after every Adam step.
Same 10,000-step schedule, with a 20,000-step continuous refit first:

| Frozen % | 0 | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 50 | 80 | 100 | w refit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D free (D 6.4) | 13.67 | 14.40 | 14.84 | 15.31 | 16.28 | 18.06 | 19.89 | 20.68 | 21.14 | 21.43 | 21.48 | 21.39 |
| **D = 0** | 13.99 | 14.51 | 15.00 | 15.50 | 16.31 | 18.20 | 19.99 | 20.79 | 21.25 | 21.54 | 21.59 | **21.59** |

Sign-consistent weights cost 0.2 mHa at the end and keep lambda_eff from growing.

A continuous L-BFGS refit with w = sign * v^2 (`--cont-iters`, CPU float64) lowers the D = 0 continuous error
13.99 -> 13.71 (6,000 it.) -> 13.47 (+12,000 it.), but that start quantizes worse (1% 14.66, 2% 15.35 against 14.51,
15.00): the refit moves the stiff angles off their grid points (next section).

## Our start inherits the public lattice

`runs/public_b/9x127x45.npz` is a continuous relaxation of the public words.  Only 23% of our final words equal the
public ones (43% within one step), and over all angles the grid offsets look uniform (mean offset^2 0.080 against
1/12 = 0.083).  But weighted by Gauss-Newton curvature, the offsets are 0.053 in the public tree, against 0.074
(log-depth) and 0.079 (Huffman).  The stiff angles stayed near their old public grid points.  This is why nearest
rounding + w refit gives 123 mHa in the public tree, but 198 in the log-depth tree and 202 in a Huffman tree,
although the expected random-rounding error is the same for all three (337 mHa, `tools/chemquant/tree_proxy.py`): the public tree
has no merit of its own for our vectors.  So our 21.4-21.6 mHa is not a from-scratch result.

Independent start: `experiments/df_init.py 9 127 45` (eigen-leaves of the target, shared bases by OMP, no public data)
then L-BFGS (float64, CPU): seed 2,886 mHa (D 822); 1,000 it. 86.8; 2,000 it. 62.3; 3,000 it. 53.1; 4,000 48.1;
5,000 45.2; 6,000 43.0; 7,000 41.4; **8,000 40.2 (D 40.8)**, gaining about 1.2 a thousand iterations.  The
independent continuous fit is three times the public-derived one (13.5) before any rounding.

The 13.47 D = 0 start, quantized with the same schedule, stayed 0.4-0.6 mHa behind the 13.99 start at every stage
(30% frozen: 21.42 against 20.79); stopped there.

## Verdict: chemistry from scratch is closed

* A table independent of the public data starts at about 40 mHa continuous with our tools (needs about 13.5 to
  quantize to about 21.5, and well under 13 to get under 20).
* Even with the inherited public lattice in the start, our quantizer ends at 21.4 (D free) / 21.6 (D = 0), against
  the public 20.0 with D = 0 and 50 of 75 columns LSB-coded.
* The ceiling of a new table is about +0.3 overall even with lossless rounding and a public-strength loader compiler
  (8 December), and we have neither.

## Tools

* `optimizer/quantize.py`, new options:
  * `--edges` (any Givens tree; the output npz now records `tree_edges`);
  * `--signs` (sign-consistent weight columns, D = 0) and `--cont-iters N [--save-cont OUT]` (continuous L-BFGS
    pre-fit, with `--signs` through w = sign * v^2);
  * `--resume` (start from saved words, every angle frozen); `--cycles/--cycle-frac/--cycle-steps`, `--ramp`,
    `--ste/--ste-lr` and `--checkpoint` (the probes above; none helped).
  * A stage that freezes nothing (a leading `1.0` in `--free`) now refits with Adam for `--fit-steps`, as documented;
    before, the default `--lbfgs-until 0.0` sent it to L-BFGS (frozen fraction 0 <= 0).  No recipe used it.
* `tools/chemquant/descent.py`: exact word descent with optional pair moves.  Candidates are ranked by an expansion of
  the error change, exact up to the quartic self term; the best ones are checked exactly before one is applied.  It
  matches a fresh recomputation to 1e-12 and runs about 0.3 s per vector visit.
* `tools/chemquant/tree_proxy.py`: expected random-rounding error of a tree, the grid offsets (plain and
  curvature-weighted), and a Huffman tree.

Commands (from `optimizer/`, WSL, GTX 1650; about 75 min each on the GPU):

```bash
python -u quantize.py runs/public_b/9x127x45.npz OUT.npz --brot 7 --edges PUBLIC_SUBMISSION.npz --smart --signs     --free 1.0,0.99,0.98,0.97,0.95,0.93,0.9,0.85,0.8,0.75,0.7,0.6,0.5,0.4,0.3,0.2,0.12,0.06,0.03,0.0     --fit-steps 20000 --stage-steps 10000                                            # 21.59 mHa, D = 0
JAX_PLATFORMS=cpu python -u quantize.py START.npz unused.npz --brot 7 --edges PUBLIC_SUBMISSION.npz --signs --x64     --cont-iters 6000 --save-cont CONT.npz                                           # continuous D = 0 pre-fit
JAX_PLATFORMS=cpu python -u experiments/df_init.py OUT.npz 9 127 45 --fit 8000     # independent start, 40.2 mHa
```
