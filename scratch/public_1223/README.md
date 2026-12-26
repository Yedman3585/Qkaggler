# Public 33.918 set (23 December): checks and analysis

Downloaded files (untrusted, outside the repository): `quantum_kaggle/external/public_1223/`
* `lij_v24/` — output of the Kaggle notebook lijiancheng123/33-91788-lb-one-toffoli-two-jobs-in-36-qubits (V24):
  `submission.zip` (sha256 `7087a4f0…`), `results.json`, `invsqrt.json`, notices; `unz/` is the unpacked archive.
* `nb/` — notebook sources (maoxin123 open challenge, wellkilo V11, lijiancheng123 V2/V17, Atakan V6, Kaliden audit).
* `maoxin_bundle/` — docs and the invsqrt builder from the dataset maoxin123/vqcc-open-challenge-33794-bundle.

Scripts here (ours; run downloaded files only through `python -I isorun.py PATHS script ...`):

| file | what |
| --- | --- |
| `isorun.py` | runs a trusted script under `python -I` with explicit sys.path entries |
| `verify_lij.sh` | official chemistry and invsqrt verifiers on the downloaded set |
| `dqi_a245.sh` | kmb → dqisim ops for the M15 DQI, then 1,024,000 shots (seed 101, the shots of the 6 Dec runs) |
| `dqi_long.sh` | 3,072,000 more shots (seed 202) for M15 `a245` and our `d856` |
| `dqi_risk.py` | expected private-board overall from a Poisson failure rate, with the verifier's R(eps_plus) |
| `dqi_official.sh` | the exact official default-salt shots of M15 through dqisim (validation) |
| `dupreuse.py` | product-reuse pool: erased products computed again while a wire was free |
| `form8.py`, `form8_ours.py` | chemistry cost of nearby forms (public loaders / our 3,620 loaders) |
| `verify_v25.sh` | official invsqrt verifier on the 33.93702 set (V30, `064a11bf`) |
| `widthprof.py` | live width per instruction, all-wires-live segments, GF(2) affine rank at probes |
| `condmap.py` | map of classically conditioned blocks (fix-up families) of an invsqrt circuit |
| `fixscreen.py` | which HMR fix-up families could become Clifford by moving the fix-up to a later moment |
| `wordinfo.py` | information content (entropy) of a chemistry angle-word table recovered from its loaders |
| `invprofile.py` | Toffolis by part (compute / phase block / uncompute), conditional weight, coarse timeline |

Outputs: `out/` (verifier JSON, dqisim logs, profiles `prof_19ac.json`, `prof_f242.json`, screen `an_f242.json`).
`ours/invsqrt_19ac00a3.kmb` is our frontier invsqrt, extracted from `submissions/submission_public_33.63202.zip`.

Findings: `experiments/results/2026-12-23-public-33918-what-improved.md`.
