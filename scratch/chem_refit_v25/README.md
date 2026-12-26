# chem_refit_v25: weight refit of the public chemistry table `0fd9ad9c` (33.93702 set), words and loaders fixed

Goal (23.12): sit above the crowd that copies the public set.  Ties at 5 decimals are ordered by the unrounded score,
and the crowd differs only in chemistry weights, so any verified gain in lambda_eff at the same words is enough.

| File | What it does |
| --- | --- |
| `run_refit.sh` | dump the model (`tools/chem_wfit.py dump`) and run `tools/chem_alfit.py` from the public point |
| `alfit_face.py` | active-set refit: fixed sign face (zeros fixed, signs as bounds, H2_I as variable), KKT multipliers, zero release |
| `squeeze.py` | Newton steps along the active constraints to new levels (e1, E_gap kept, e2 moved) |
| `squeeze2.py` | the same plus the error_1 assignment edge: one constraint per competing cycle of the row-eigenvector matching |
| `make_npz.py` | public npz with new W (= w) and H2_I (= W + sum_b w) |
| `verify_sq.sh`, `verify_sq2.sh` | official chemistry verifier with the 15 public loaders |
| `build_zip.py` | public zip with `dfthcsos/submission.npz` replaced (deflate), member SHA-256 printed |

## Results

* `chem_alfit.py` from the public point: no feasible point better than the public (best 46.862147; stalls at kinks).
* The public point is a KKT point of its sign face: 11,545 of 51,435 weights exactly 0, all 405 copies single-signed,
  KKT residual 1.5e-4 with mu = (0.0013, 0.0397, 0.0059) per mHa for (e1, e2, E_gap); no zero has a negative release
  slope.  So no real lambda_eff gain is left at these words by local moves.
* The public margins: e1 and e2 at 20 mHa − 1e-6 mHa, E_gap at floor + 9.995e-10 Ha.  e2 has the largest multiplier;
  its Frobenius norm is accurate to ~1e-15 Ha, so its margin can shrink to 1e-10 Ha safely.
* **Trap:** `squeeze.py` (e2 → 19.9999999 mHa, step 1.2e-9) fails the official verifier with error_1 = 20.0521 mHa.
  error_1 pairs the one-body rows with eigenvectors of h1' by `linear_sum_assignment` on |overlap|, and the public
  point sits on the edge of its assignment: cycles rows (7, 23) and (51, 73) lose to a swap by only 2.39e-9 and
  1.80e-7 in summed overlap.  Holding each cycle's margin at its public value keeps the assignment.
* `squeeze2.py`: lambda_eff 46.862092599513 → **46.862092564120** (−3.54e-8), official verifier PASS (78,016 loader
  shots), score **244,109,794.9967** against 244,109,795.1810 (−0.184).  npz `c1109096`, zip
  `submissions/submission_A_v30_chemsq2.zip` (`50d140b5`, invsqrt `064a11bf`, DQI `a245d193`, public loaders).
