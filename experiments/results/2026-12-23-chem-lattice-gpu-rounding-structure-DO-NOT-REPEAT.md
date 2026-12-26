# 23 December: chemistry on the b7 lattice. GPU descent, structure of the rounding loss, three repairs (не повторять)

**Verdict.** Our own 9×127×45 fit cannot be brought to error_2 ≤ 20 mHa on the b7 lattice by any of today's
methods.

* The fastest exact lattice descent stalls at about 60 mHa.
* The rounding loss is concentrated, but every structural repair cuts it by a factor of 2–4, not by the ~20 needed.
* Gate C still stands: we need our own continuous basin as good as and as roundable as the public one. No repair of
  our basin (16.2–16.5 mHa) gets there.

Scripts are in `scratch/chem_gpucd/`. Start fit: `chem_fit/runs/noise_nu0.npz` (16.225 mHa, nearest rounding 354.0).

## 1. Exact lattice descent on the GPU (`gcd.py`)

* Same objective and move algebra as `chem_lattice/cd.py`.
* Every candidate (75 words × ±1, ±2) is scored exactly; there is no screening.
* A whole row visit runs inside one jitted loop.
* H is rebuilt every 64 rows; float64 is checked at the end of each sweep, and w is refit with L-BFGS 300 after every
  sweep.
* Speed is about 3.5× faster than the 2-core CPU version: a sweep takes 3–5 minutes.
* Run: start from `chem_lattice/run2.npz` (81.276), `--moves 100`.

| sweep | before | after CD | after w | accepted moves |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 81.276 | 72.738 | 70.804 | 67,467 |
| 1 | 70.804 | 67.829 | 66.976 | 43,929 |
| 2 | 66.976 | 65.349 | **64.873** | 35,231 |

The gain shrinks by about 3× per sweep, so the limit is about 60 mHa. Stopped. The checkpoint is `g127_a.npz`.

## 2. Where the rounding loss sits (`sens.py`, `sens2.py`, `stiff.py`)

**By pair block.** dH = H_round − H_cont, nearest rounding, w fixed, |dH| = 353.6:

| block | pp×pp | pp×pq | pq×pq |
| --- | ---: | ---: | ---: |
| dH, mHa | 129.5 | **324.0** | 57.6 |
| T', mHa | 12,030 | 1,735 | 846 |

The loss is the perturbation of the off-diagonal parts of X, |dA_offdiag| = 0.224. It is multiplied by the large
Coulomb diagonals, |A_diag| = 6.62, in the pp×pq block.

**By group.** Rounding one group alone gives 79–149 mHa for every group. No single group is the culprit.

**By angle**, first-order Gauss–Newton:

* Predicted loss is 145,480 mHa² against 125,300 measured.
* The top 1% of angles (857) carry 54% of the loss and come from 143 vectors.
* 66 vectors carry 50% of the loss and 178 carry 80%.
* The stiff vectors are heavy: |g| = |A_rᵀw_rb| has median 0.364 against 0.070 over all vectors.
* Group 8 holds 34 of them.

**Coulomb block alone.** If the diagonal pp×pp block were given to one exact "diagonal" group of standard-basis
vectors, rank C = 45 would still leave 264 mHa on that block alone. Rank 60 leaves 162 mHa; only rank 76 leaves 0.

## 3. Repairs tried

| repair | result | contradiction |
| --- | --- | --- |
| **exact carriers**: 76 vectors e_i (exact on the lattice) added to every group, w refit (`aug_test.py`, B' = 203) | 218.2 → **156.0** mHa (loss in mHa² halved) | the off-diagonal error dA_offdiag stays; it needs ~200× less loss, not 2× |
| **confined supports**: vectors restricted to unions of the 20 `SITES` (`chem_form/support_bound.py`, exact lower bound) | only intra-site: ≥ 1,473 mHa; top 160 of 190 site pairs: ≥ **52.4** mHa | every one of the 190 site pairs must be bridged: the word table is dense and the sparse-loader idea is dead |
| **lattice kick**: continuous Adam 20k from the lattice point 64.87 (`words2seed.py`, `run_fit.py`) | **16.507** mHa, D 0.35; nearest rounding of the result **332.0** | it falls back into an equivalent basin with the same sensitivity (354 → 332) |
| **gentle relax-and-round cycle**: Adam 3k, lr 3e-4 → 1e-4, from the same lattice point (`cont2words.py`, `roundcheck.py`) | 18.722 mHa continuous, nearest rounding **286.0** | the optimizer leaves the lattice at once (sub-step tails); one cycle is far above the 60 mHa stall, so the cycle fails |
| **split heavy vectors** (paper): two lattice copies of each heavy vector, interlaced rounding, w refit | first-order loss on split vectors ÷4; with 20 per group (80% of the loss) the total is ÷2.5 → ≈ 43 mHa after CD, at B = 147 (+810 inner T) | worse than the shape it would have to pay for |

## 4. Why the gap is structural

* **Budget.** At 16.2 mHa continuous, the room to 20 mHa is 400 − 263 = 137 mHa².
* **Our losses.**
  * nearest rounding, w refit: 47,600 mHa²;
  * CD at the stall: ~3,900 mHa²;
  * staged quantizer (closed note 12-10): 409 mHa² for just the first 10%.
* **Public start.** The same tools from the public start (13.67 continuous, a relaxation of its own lattice) give
  21.39 mHa.
* **What is needed.** Both of these: a continuous basin ≤ 13.6 mHa, and a sensitivity per stiff angle 10× below
  ours. The stiff 1% costs us +208 mHa² against +20 for the public start.
* **What the repairs give.** Each of the four repairs changes only the sensitivity, and only by factors of 2–4.

## What would reopen it

* Our own continuous basin ≤ 13.6 mHa whose staged quantization costs ≤ 140 mHa² for the first 10% frozen (the
  public start costs 139).
* Or a new quantization principle that reaches ≤ 20 mHa from our basin in a quick probe: one group rounded, the rest
  refit, loss ≤ 15 mHa² for that group.
