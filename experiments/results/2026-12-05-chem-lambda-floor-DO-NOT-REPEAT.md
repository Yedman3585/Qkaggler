# DO NOT REPEAT — chemistry lambda_eff is already at its floor (не повторять, уже проверено)

**Verdict:** with the verifier's fixed `beta_1`, `lambda_eff` cannot go below **46.786180**.
The public 33.40 chemistry has 46.910582 (0.266% above), the milestone 46.923700 (0.294%).
A chemistry gain must come from `T_total * Q_total`, not from Lambda.  Do not spend training
runs on lowering Lambda / lambda_eff; spend the error budget on a cheaper shape, fewer bits or
cheaper loaders.

```bash
python tools/chem_lambda_floor.py RUN/submission.npz      # or a submission .zip; ~1 min
```

## Why

From `verifiers/dfthcsos/scoreinfra/dfthc_math.py` (P, Nn = sums of positive and |negative|
eigenvalues of `h1_prime`):

```
E_gap = c0 + 2*Nn + 0.5*sum(W^2)                      c0 = E_upper - ecore + eta*beta_1
delta = 2*Lambda - E_gap = -c0 + 2*P + 0.5*sum_rc [(|w_rc|_1 + |W_rc + sum_b w_rbc|)^2 - W_rc^2]
lambda_eff^2 = E_gap * delta
```

`P >= 0` and every bracket is `>= 0` (triangle inequality), so `delta >= -c0`.  `c0` uses only
fixed data (`E_upper`, the FCIDUMP's `ecore`, `eta`, and the baseline `beta_1` the verifier
loads from `FeMoCo76o113e.fixed_shifts.npz`): **c0 = -559.132473**.  With `E_gap > 3.914898`:
`lambda_eff > sqrt(3.914898 * 559.132473) = 46.786180`.

| | public 33.40 (`4f814bfe`) | milestone 32.86 |
| --- | ---: | ---: |
| error_1 / error_2 (mHa) | 20.000000 / 20.000000 | 19.995851 / 19.999800 |
| Lambda | 283.012369 | 283.169371 |
| E_gap | 3.914898 | 3.914901 |
| delta = 2 Lambda - E_gap | 562.110 | 562.424 |
| of which -c0 / 2P / bracket | 559.132 / 2.936 / 0.041 | 559.132 / 3.009 / 0.282 |
| lambda_eff | 46.910582 | 46.923700 |
| above the floor | 0.266% | 0.294% |

The remaining 0.27% is `2P`: `h1_prime` still has 18 positive eigenvalues.  Removing them at
fixed one-body words moves `error_1`, which is already at 20.000000 mHa, so even this is not free.

## Consequence for the score

Chemistry cost is effectively `46.8 * T * Q`.  For the public 33.40 set (9x127x46, b7, J=5):

| T part | Toffolis | Q part | qubits |
| --- | ---: | --- | ---: |
| ANGLE loaders (both passes) | 6,608 | inner-prep temporary (QROAM, k=4 forced by the formula) | 287 |
| inner state prep (about R*C*ceil((B+1)/16)) | 4,213 | outer + inner persistent | 83 |
| Givens rotations 2*75*(2*brot-1) | 1,950 | word registers J*brot | 35 |
| outer state prep | 337 | | |
| **total** | **13,108** | **total** | **405** |

The inner-prep temporary 287 is chosen by the cost model (largest QROAM block below
`brot*(N-1)` qubits), not by the submission; it stays 287 at b6 and b7 for `B=127` and
`257 <= R*C <= 512`.

## Also checked: no physical ceiling helps either

`delta >= E_max - E_upper` also holds physically (the factorized Hamiltonian's spectrum lies in
`[E_SOS, E_SOS + 2 Lambda]`).  A UHF estimate of the highest-energy determinant of the FCIDUMP
gives `E_max - E_upper >= 95.1` Ha, i.e. only `lambda_eff >= 19.3`.  That is much weaker than the
formula floor above, so it does not constrain anything.
