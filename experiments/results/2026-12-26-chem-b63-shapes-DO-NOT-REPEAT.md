# DO NOT REPEAT: chemistry shapes with B = 63 from the public fit (closed 26.12)

**Verdict:** an 18x63x28 table reaches only about 25 mHa continuous with our tools (the price needs about 12-13), and
at equal effort it stays 1.6x worse than 9x127x45 from a start of the same quality.  Expected limit about 21 mHa.
Also, any new table loses the public loaders (3,210 a pass) and falls back to ThemBones' public compiler (3,612) or
ours (4,143-4,400), which takes 0.4-1.6 overall off the prices below.

Scripts: `scratch/medal_track/chemshape/` (`split.py`, `fade_split.py`, `gnfit.py`, `distill.py`, `cut_one.py`,
`perturb.py`).  Runs: WSL `~/chemshape/`.

## Why it looked worth it

Verifier cost model (`scoreinfra/costs_prepare.py`): the inner QROAM costs `R*C*ceil((B+1)/16) + 16*b2` Toffolis and
`15*b2 + ...` temporary qubits, with `b2 = ceil(log2 B) + 11`.  At B = 63 a column costs half as much as at B = 127,
and Q drops from 405 to 388.  Prices, with lambda_eff 46.862 and X6's invsqrt and DQI:

| Shape | T | Q | public-quality loaders | ThemBones compiler | ours |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9x127x45 (X6) | 12,842 | 405 | 33.94 | | 32.44 |
| 18x63x28 | ~11,480 | 388 | ~35.7 | ~34.9 | ~34.3 |
| 16x63x28 | 10,576 | 388 | 36.73 | ~35.9 | 34.99 |
| 15x63x24 | 9,808 | 386 | 37.73 | ~36.9 | 35.92 |

Rank is not the limit.  The best PSD approximation of T' of rank 405 is 3.9 mHa; at rank 448 it is 2.35 mHa.

## Measurements (start: the public 13.67 continuous fit `optimizer/runs/public_b/9x127x45.npz`)

| Step | error_2 (mHa) |
| --- | ---: |
| abrupt split into 18x63x28 (spectral halves, the weakest vector dropped) | 3,256 |
| + 4 exact ALS weight sweeps | 1,430 |
| + Adam 10k, lr 3e-3 | 38.47 |
| + Adam 60k (1e-3) + L-BFGS 20k, kappa 1e-5 (22 min GPU) | **25.97** (D 1.6) |
| + Adam 120k at 3e-4 (long run `c18`, still going) | 25.0 |
| our Gauss-Newton (`gnfit.py`, f64 CPU) 120 steps from 38.47 | 29.81 (D 147, no D term) |
| continuation split (`fade_split.py`): cross blocks faded by a growing penalty | in-model 42.0 at the cut, cut 272, then 41 after 5k (stopped) |
| qweqasd's published 16x63x28 init + 4 ALS sweeps (data only, their code not run) | 1,566 (no better than our split) |

**Calibration.**  9x127x45 with the public vectors perturbed (sigma 0.18) to the same post-ALS error (1,377 mHa), run on
the same schedule: 21.38 after Adam 10k (vs 38.47), 16.50 after Adam 60k (vs 28.69), **14.57** after L-BFGS 20k (D 0.33; vs 25.97).  That is 1.6-1.8x lower error at
equal effort.

**Why the split fails.**  The cross blocks hold only 5.3% of the squared weight, yet cutting them costs about 3.5 Ha.
Cutting any single public group alone costs 430-1,340 mHa.  Dropping just its weakest vector without a refit already
costs +4 to +16 mHa.  The Coulomb part ((pp|qq) is 12.03 of the 12.18 Ha target) lives on nearly positive columns that
span the whole group, so the lost cross terms add up coherently.  Locally, two 63-vector groups reproduce public group
0 (norm 3.6 Ha) only to 27.5 mHa (`distill.py`, 12k steps).

## Also closed this day

* `codrin18/vqcc-private-circuits`, the owner's own circuits:
  * invsqrt 57 qubits, 125,959;
  * DQI 927 qubits, 417k Toffolis, 4.27e11;
  * chemistry 9x143x44 at brot 8 with 19 loaders, 380.9M.
  Worse on all three tasks.
* J = 4 batching (19 loaders): Q -7 (-1.7%), but four more loaders cost about +500 a pass (+7.7% T).
* `guoxiangwangs/vqcc-chemistry-interior-refit`: a weight refit at fixed words for stability; cost unchanged.

## What would reopen it

An independent optimizer that reaches <= 14 mHa on 9x127x45 from a non-public start (handoff gate C).  It would also
have to reach <= 13 mHa at a B = 63 shape and bring a loader compiler close to 3,210 a pass for new words.
