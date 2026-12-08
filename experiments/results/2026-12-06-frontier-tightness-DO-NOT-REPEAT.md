# DO NOT REPEAT — the 33.62344 frontier is tight in every cheap direction (не повторять, уже проверено)

Checked on 6 December on the public 33.62344 set (`~/ds/ozer3362`: invsqrt `19ac00a3`, chemistry with Aaron
Flouro's 15 loaders at 3,225 Toffolis a pass).  None of these gives a gain.

## 1. invsqrt: the rotation angles are already optimal for the phase margin

`tools/invsim.cpp` simulates the circuit exactly on all 3,133,452 inputs (0.4 s, 14 threads) and reproduces the
official cost (60,127.85, 1,433.25 Toffolis, 33 rotations, eps 3.0347e-13, worst ratio 0.9988234 at x=484).
`tools/invsqrt_angle_lp.py` re-optimises the 33 rotation angles for the largest minimum margin (LP over all
inputs, cutting planes, HiGHS): the LP optimum equals the present margin (5.88e7 units at x=1395).  Saving 0.
kozykappa's public audit found the same ("rotation minimax leaves about 0.00014").

```bash
g++ -O3 -march=native -std=c++17 -pthread -o invsim tools/invsim.cpp
python tools/invsim_compile.py invsqrt.kmx inv.iops && python tools/invsim_ref.py ref.bin
./invsim inv.iops ref.bin --dump rot.bin && python tools/invsqrt_angle_lp.py rot.bin ref.bin
```

## 2. invsqrt: no free width reduction (36 -> 35 needs a new design)

* Exact liveness (`invsim --live`, value of every target over all inputs): 36 qubits are non-zero at the same
  time on 6,896 operations.  Re-allocating registers cannot free a qubit.
* Affine rank (`tools/invrank.cpp`, 512 random inputs): on 5,823 operations all 36 qubit values are GF(2)
  affinely independent, so no qubit can be uncomputed with CX gates alone at those points.  Any width cut must
  recompute something with Toffolis.

## 3. Chemistry loaders are at the counting bound of their architecture

The public loaders cache 82 features (more in k=0,1,5,7,11) and write about 5.1 products per generic output.
Count the information: a product f*g of two features from a space of dimension d, with an output mask over G
generic outputs, fixes at most 2d + G bits; the G outputs carry G*(1219 - d) bits modulo the free features.
For the 24-output loaders (d about 99): products >= 24*1120/222 = 121; the public uses 118-123.  Optimising
the number of caches C too (cost C + G*(1202-C)/(2C+58)) gives a floor of about 202 for 24 outputs (public
205) and 225 for 30 outputs (public 239-245, limited by the 82 free qubits).  Best case for a perfect compiler:
about -40 to -80 Toffolis a pass (+0.07 to +0.14 overall).  J=6 or J=7 batching loses (fewer ancillas under the
128-qubit cap, more generic outputs, +7/+14 qubits).

Also found: the `angle_words` stored in the public npz differ from the words the loaders produce in 1,246
entries; the differences are sign gauge only (identical metrics).  The verifier uses the loader words.
2,329 words (2.55%) are exactly dead (their parent amplitude is exactly zero).

## 4. Chemistry weights at fixed words: no cheaper copy count

`tools/chem_wfit.py` evaluates error_1, error_2, Lambda, E_gap and lambda_eff exactly at fixed words in 0.03 s
(two-body Gram blocks; matches `evaluate_words` to 1e-12).  `S` and `beta_1` are fixed by the verifier, so only
w (R,B,C) and W (R,C) are free.

| Fit at the loader words | error_2 (mHa) | lambda_eff | bracket | mixed-sign copies |
| --- | ---: | ---: | ---: | ---: |
| public weights, C=45 | 20.0000 | 46.861528 | 0.000 | 0% |
| error_2 minimum over w, C=45 (L-BFGS, 3,000 it) | 19.5821 | 49.51 (W not refit) | 11.8 | 100% |
| error_2 minimum over w, C=44 (weakest copy per group dropped, L-BFGS, 3,000 it) | **20.5694** | | | |
| error_2 minimum over all PSD Gram matrices (any C; FISTA) | 17.729 | | | rank about 105 |

**C=44 is infeasible at these words even with free signs and lambda_eff ignored** (20.57 mHa > 20).

The public weights keep every copy single-signed (bracket 0, lambda_eff at its floor); the 0.42 mHa they leave
on the table buys that.  Dropping a copy raises the unconstrained minimum to 20.57 mHa, above the limit before
any sign or lambda_eff constraint (every unit of the bracket would add a further 0.09% to lambda_eff).  The per-group
spectrum decays slowly (the 45th eigenvalue is still about 1.2% of the first).
`tools/chem_alfit.py` (augmented Lagrangian, JAX) stalls at the one-norm kinks, as goodpjw2008 reported for
SQP / Newton-CG.

Shapes with B just above 76 (13x79, 14x79: cheaper inner prep and fewer loader rows) are not worth a training
run: groups of 60 already needed about 3,000 vectors for 20 mHa before rounding
(see [fixed-words shape](2026-12-05-chem-fixed-words-shape-DO-NOT-REPEAT.md)).

## What is left

Every remaining lever needs new generator work: a new invsqrt arithmetic design (one qubit = +0.32), a new
chemistry table with relations in the five expensive loaders plus GPU loader searches (goodpjw2008 / Aaron
Flouro block synthesis; about +0.2 to +0.3), or a DQI decoder change (needs a generator; the frontier's is not
public).
