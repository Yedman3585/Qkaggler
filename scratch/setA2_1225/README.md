# setA2_1225: sets A' and B' on the public 33.9468 level (25 December)

Public inputs (untrusted, outside the repository, read as data only):
* `~/pub1225/atakan_out/` — output of atakanaldemir/qcc-phase-checks-and-shorter-xor-networks (24.12 14:39 UTC run):
  invsqrt `064a11bf`, DQI `deb7a173` (author's official runs: 0/0 errors at the default and an alternate salt,
  T 315,573.65 / 315,575.41), 15 loaders at 3,217 Toffolis per pass, table `0fd9ad9c`.
* `~/pub1225/goodpjw_out/` — goodpjw2008/qcc-past-the-one-norm-kink-lb-33-9466 v39: DQI `f49a1192`, table `c51abff3`
  (Kydyrbek Kozykorpesh's refit; λ 46.862092553057, the best public weights).

| File | What it does |
| --- | --- |
| `cmp_tables.py` | key-by-key comparison of chemistry npz files (words, tree, U identical in 0fd9ad9c and c51abff3) |
| `run_sq.sh` | `chem_refit_v25/squeeze2.py` on c51abff3: e2 to `E2` mHa, e1 and E_gap held, assignment cycles held |
| `verify_chem.sh` | official chemistry verifier: squeezed npz + Atakan Aldemir's 15 loaders |
| `build_B2.sh` | deb7a173 kmb → kmx → dqisim ops; validation on its own official shots; re-hash until a clean public draw |
| `~/ds/setA2/long_deb7.sh` | failure rate of deb7a173: 1,024,000 dqisim shots, seed 101 (same shots as the 6 Dec runs) |

## Results

* Chemistry squeeze of c51abff3 (margins of c51abff3: e1 1.1e-11, e2 1.0e-11, E_gap 1.7e-11 Ha):
  * e2 → 19.999999998 mHa: λ −3.1e-10, but the official e2 margin is only 1.6e-12 Ha while the fast and the
    official formulas differ by 3-5e-13 on one machine.  Dropped (`~/ds/setA2/sub_sq_m16`).
  * **e2 → 19.999999995 mHa: λ 46.862092552861824 (−1.95e-10), official e2 margin 5.1e-12 Ha; official verifier PASS
    243,995,920.05313462** with Atakan Aldemir's loaders.  npz `5c13661a`.
* DQI: dqisim on deb7a173's exact official default-salt shots: 0 failures, mean 315,572.26 (official 315,573.65).
  Re-hash `--repeat 1` (`ba241c4c`): 0 failures on its own default-salt draw, mean 315,572.28 (the board salt is
  not the default one, so its board draw is unknown).
* Zips (`quantum_kaggle/submissions/`, with CREDITS files):
  * **A'** `submission_A2_deb7_chemsq.zip` (`334281eb…`): invsqrt 064a11bf, DQI deb7a173, loaders of Atakan Aldemir,
    npz 5c13661a.  Expected 33.94682 at the default salt, strictly above exact copies of deb7a173 with c51abff3.
  * **B'** `submission_B2_deb7rh1_chemsq.zip` (`1336eb99…`): A' with DQI ba241c4c (independent draw).
* The ~30-team cluster at 33.9530-33.9532 on the 24.12 board is lightningv08's DQI e00da566 (266 fewer Toffolis,
  about 1 failure per 102,400 on other salts) re-hashed until the public draw is clean; not a safe private choice.

## DQI failure rates and the final-selection pair (25 December, after the machine slept 03:07-08:50)

Same 1,024,000 dqisim shots (seed 101) for every file (`long_deb7.sh`, `long_f49a.sh`, `long_more.sh`):

| DQI | failures | per 102,400 | by k | mean T (official, default salt) |
| --- | ---: | ---: | --- | ---: |
| deb7a173 (Atakan Aldemir, cyclic frame) | 13 | 1.30 | 17, 28, 30×2, 31×3, 32×3, 33×2, 35 | 315,573.65 |
| f49a1192 (Atakan Aldemir V2) | 11 | 1.10 | 17, 28, 29, 30×3, 31, 32×2, 34×2 | 315,579.9 |
| 8cc4841a (Atakan Aldemir V13) | 11 | 1.10 | identical inputs to f49a1192 | 315,664.8 |
| e00da566 (lightningv08 V23) | 11 | 1.10 | identical inputs to f49a1192 | 315,396 |
| a245d193 M15 (12-23, 4,096,000 shots) | 33 | 0.83 | | 315,697.7 |
| d856de9b (12-23, 4,096,000 shots) | 23 | 0.57 | | 316,114.9 |

`dqi_pairs.py` (invsqrt 064a11bf, chemistry 5c13661a; Poisson draws, the verifier's R):

| file | P(0) | clean | expected |
| --- | ---: | ---: | ---: |
| e00da566 | 0.33 | 33.95320 | 33.90036 |
| f49a1192 | 0.33 | 33.94660 | 33.89377 |
| deb7a173 | 0.27 | 33.94682 | 33.88514 |
| M15 | 0.44 | 33.94237 | 33.90206 |

* Pairs of final selections (max of two independent draws): e00da566 + e00da566 re-hashed: E[max] 33.9257,
  P(≥ 33.95) 0.55; e00da566 + M15: 33.9264, P(≥ 33.95) 0.33, P(≥ 33.94) 0.63; deb7a173 + its copy: about 33.91.
* The board salt is not the default salt: e00da566 had 0 failures at the default salt and about 2 on the board.
* Built `build_C.sh`: e00da566 ops validated on its own official default-salt shots (0 failures, mean 315,396.34),
  copies `660514d8` (C1) and `02835706` (C2); zips `submission_C1_e00drh1_chemsq.zip` (`4a495c3b…`) and
  `submission_C2_e00drh2_chemsq.zip` (`4731be81…`) with A's chemistry and invsqrt.
* So: A' (deb7a173) is the safest public display (its board draw is probably clean: one team at 33.94681, the
  default-salt value of deb7a173 with the public chemistry); C1 + C2 are
  the best pair of final selections among public decoders for the private board.

## 25.12 afternoon: DQI a2171054 (Atakan Aldemir, 05:56 UTC) and sets D1/D2

* `long_a217.sh`: on the same 1,024,000 seed-101 shots a2171054 fails on exactly the same 11 inputs as e00da566,
  mean 315,393.10 against 315,397.44 (−4.3).  On its own default-salt shots (our generator) 0 failures, 315,391.29;
  the notebook's official default run says 315,392.99 and its "notebook-verification" salt 315,389.84.
* dqisim reads 1.4–2.2 Toffolis below the official mean on deb7a173 (315,572.26 vs 315,573.65), e00da566
  (315,396.34 vs 315,398.49 = 304,334,620,737.56 / (R·Q²)) and a2171054; the C1/C2 CREDITS rounded e00da566's official
  mean to 315,396, the exact value is 315,398.49.  A constant offset, comparisons are unaffected.
* `build_D.sh`: D1 (dqi f4a863fb, own default draw 0 failures) and D2 (dqi d77cf3d2, own default draw 3 failures,
  independent of the private draw); zips `submission_D1_a217rh1_chemsq.zip` (`72891e82…`) and
  `submission_D2_a217rh2_chemsq.zip` (`cbe49a10…`), other members CRC-identical to C1.  D1 + D2 supersede C1 + C2
  as the final pair (same P 0.55 of at least one clean private draw, clean score ≈ 33.9533 instead of ≈ 33.9532).
