# 11 December: a GPTQ quantizer for chemistry, and why it cannot reach brot 6 (не повторять)

**Closed by the user's decision on 11 December.**  The full-scale `--gptq` run was not completed and is not needed:
its best case (about 19.5 mHa at brot 7) does not change the verdict below.

The user's direction after DQI closed: "Химия: квантователь" (a better angle quantizer than the public one).

## What a better quantizer would have to buy

Any new table needs new loaders.  Our loader compilers are about 8% above the public 3,224 a pass
(2026-12-05 calibration, 2026-12-09 architecture).  Costs from the verifier's `SpinFreeData_V1`
(formula T: 6,422 at 9x127x45 brot 7; -1 copy is about -80; brot 6 is -300 Givens) and overall
~ chem^(-1/3) from the public 33.632:

| Table (loaders at our +8% unless noted) | T | Q | Overall |
| --- | ---: | ---: | ---: |
| public, brot 7, C=45 (public loaders) | 12,862 | 405 | 33.632 |
| brot 7, C=42 | 13,138 | 405 | 33.40 |
| brot 7, C=40 | 12,979 | 405 | 33.53 |
| **brot 6, C=45** | 12,516 | 400 | **34.08** |
| brot 6, C=45, public-quality loaders (products x 6/7) | 12,042 | 400 | 34.52 |

Fewer copies at brot 7 lose to the loader penalty.  Only brot 6 pays, and it needs error_2 <= 20 mHa
with twice the rounding step: from the 13.67 mHa continuous start, at most 213 mHa^2 of rounding
loss, where our staged quantizer loses 274 mHa^2 at brot 7 and the loss scales as step^2 (x4).
So brot 6 needs about 5x less loss than our staged quantizer.

## Gauss-Newton model of one group (`tools/chemquant/hessprobe.py`)

Exact GN form of error_2^2 in one group's 9,525 angles and 5,715 weights, weights eliminated
(other groups fixed).  Checks: a random small step gives 30.560 (exact) against 30.557 mHa^2
(model); the weight block has exactly 990 null directions, the copy-mixing gauge C(C-1)/2.  The
reduced angle Hessian spans 4.7e-11 to 9.3 (median 2e-5): a huge soft subspace.

| Group 0, other groups fixed, group weights refit | Model (mHa^2) | Exact (mHa^2) |
| --- | ---: | ---: |
| nearest rounding | 2,449 | 2,425 |
| staged (12 stages, curvature x offset^2) + +-1 descent | 98 | 4,934 |
| GPTQ, act order, undamped | 59 | 3,451 |

Undamped, the error feedback moves soft angles far outside the range where the model holds: the
model's 40x gain is not real.  The feedback needs a trust region.

## Exact comparison with full refits (`tools/chemquant/gptqprobe.py`)

Group 0 rounded by each method; then every other angle and all weights refit by L-BFGS (float64,
exact objective, 1,000 iterations; staged: 300 per stage + 1,000).  Continuous baseline after the
same refit: 13.557 mHa.

| Method | error_2 (mHa) | Loss over continuous (mHa^2) |
| --- | ---: | ---: |
| nearest rounding | 19.915 | 212.8 |
| GPTQ, damping 1 x mean curvature | 18.771 | 168.5 |
| GPTQ, damping 0.1 | 17.434 | 120.2 |
| staged (3, 10, 25, 50, 100% of the group, nearest, refit after each) | 16.876 | 101.0 |
| GPTQ, damping 0.01 | 16.155 | 77.2 |
| **staged + GPTQ in each stage (damping 0.1)** | **15.995** | **72.0** |

GPTQ rounding (sequential nearest rounding with damped error feedback) cuts the loss of the staged
method by about 29%.  Applied to the whole table that would be 21.39 -> about 19.5 mHa (D free) and
21.59 -> about 19.7 (D = 0) at brot 7: public parity, not 5x.  At brot 6 the same method would
lose about 4 x 192 = 770 mHa^2 (about 31 mHa), far over 20.

The L-BFGS refits here are weaker than the pipeline's Adam (the staged probe loses 101 on one group,
the full pipeline 274 on nine), so the 29% is an estimate of the relative gain only.

## Full-scale test: not completed

`quantize.py --gptq DAMP` (new option): each stage's picked angles are rounded by GPTQ in pick order
inside each group's GN model (Schur complement over the group's other free angles, which take the
feedback), then the usual Adam refit.  The run on the `q45_long` schedule (21.39 mHa) was stopped by
the system for low memory before its first stage.  Environment notes:

* `~/venv-jax` (Python 3.12) has a CPU-only jaxlib; the earlier runs used
  `/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux` (Python 3.13, CUDA JAX on the GTX 1650),
  where `PYTHONPATH=Qkaggler/kickmix` imports the local `kickmix.so` (built for CPython 3.13).
* The host side of `--gptq` peaks at about 2-3 GB (one group's 9,525^2 model at a time).

```bash
# from optimizer/, WSL
DFTHC_DATA=... DFTHC_STARTER=... PYTHONPATH=../kickmix /mnt/c/.../.venv-linux/bin/python -u quantize.py \
  runs/public_b/9x127x45.npz OUT.npz --brot 7 --edges PUBLIC_33.62524/submission.npz --gptq-cache DIR \
  --smart --gptq 0.03 --stage-steps 10000 \
  --free 0.99,0.98,0.97,0.95,0.93,0.90,0.85,0.80,0.75,0.70,0.60,0.50,0.40,0.30,0.20,0.12,0.06,0.03,0.0
```

## Verdict

A better quantizer exists (GPTQ-style rounding, about -29% loss), but the only chemistry outcome that
pays with our loaders is brot 6, which needs about -80%.  Chemistry stays closed for the 34 target
unless a public-quality loader compiler appears (then brot 7 with fewer copies pays a little) or a
quantization method several times stronger than GPTQ is found.
