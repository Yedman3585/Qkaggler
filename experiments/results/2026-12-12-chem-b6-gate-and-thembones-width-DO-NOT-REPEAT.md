# 12 December: chemistry brot-6 rounding gate and ThemBones' invsqrt generator at lower width (do not repeat)

Two checks, both closed.  The user asked for both: "ок жду результат теста, параллельно начни invsqrt 35 кубитов".

## 1. Chemistry brot 6: rounding gate on group 0 — closed

**Question.** Can a stronger rounding than GPTQ put the public continuous fit (`optimizer/runs/public_b/9x127x45.npz`)
on the 6-bit angle grid?

**Pass bar.**
* Brot 6 pays (T 12,516, Q 400): about 34.08 overall with our loaders, 34.52 with public-quality loaders.
* The budget for the whole table is about 216 mHa² over the continuous fit (20² − 13.5567²).
* Group 0 held about 40 % of the brot-7 loss, so it had to reach ≤ 80 mHa².
* Rule set before the run: below 1.5x better than GPTQ, stop the method.

**Method.** `tools/chemquant/gate_b6/tabuprobe.py` (log `tabu_b6.log`).
* GPTQ (damped error feedback on the reduced angle Hessian) on group 0 (n = 9,525).
* Then tabu search with ±1-step moves on the quadratic model, tenures 60 and 400, aspiration, trust region of 3 steps.
* Every candidate scored by an exact refit (1,000 L-BFGS iterations, about 390 s).

| Rounding (brot 6, group 0) | Model loss (undamped) | True loss after refit, mHa² over continuous | Refit error |
| --- | ---: | ---: | ---: |
| nearest | 32,357 | — | — |
| GPTQ damp 0.01 | 1,763.5 | **1,022.9** | 34.74 mHa |
| GPTQ damp 0.003 + tabu (tenure 400) | 1,207.2 | 1,032.1 | 34.87 mHa |

**Verdict: closed.**
* The best result is 12.8x above the bar.  It is also 5x the budget of the whole 9-group table.
* Tabu cut the model loss by 31 %, but the true loss went up 0.9 %.
* At brot 6 the moves are 6–9 grid steps, so the quadratic model no longer ranks candidates.  Lattice CVP on the same
  model would hit the same wall, so it was not run.
* Quantization-aware training with STE was already closed at brot 7 (`2026-12-10-chem-own-quantization-pipeline`).
* Brot 6 is closed for every rounding method we have.

## 2. invsqrt below 36 qubits with ThemBones' generator — closed

**Setup.** ThemBones' full pipeline (`syed_portfolio/thembones/invsqrt`, `src_dq18c` + `tools` + `cfg_dq18c.json`)
now runs locally under WSL.  Scripts are in `tools/invsqrt_width/thembones_local/`; they use session-scratch paths.
* Inputs:
  * `setup.sh` writes `chain.npz` (target, tol) and the local config.
  * The config's `<HOME>` paths point to `~/inv35/src`.
  * `_fc18m9` is off, because `m9dev.json` is not in the portfolio.
* Emit:
  * `emit_tb.sh` calls `r64_inv_stack_xcrun.py emit` with their environment (`tb_env.sh`: S5LEND, C1*, FCGEN, R55_NET)
    and the r59b0 angles.
  * The kickmix conversion needs `.venv-linux` (Python 3.13); `-I` drops PYTHONPATH, so the path is inserted in code.

**Reproduction at cap 39.**
* Emit: 40 wires, sha `f06c6e1c` (theirs is `8358a08e`; the difference is the missing m9dev program).
* Official verifier, 1 shot per x (`verify1.sh`, 6 s):
  * all 3,133,452 inputs pass;
  * Toffoli 1,402.38 (theirs 1,401.87);
  * 33 rotations at eps 2.68e-13, worst error/tolerance 0.99955;
  * **C = 1,640.05** (rotations add 237.7);
  * score 65,602 at 40 qubits.
* Their final 39-qubit file (`c639a045`, Toffoli 1,379.4) is therefore about C 1,617, score about 63,060.  That is worse
  than the public 36Q `19ac00a3` (60,128).

**Width sweep** (`sweep.sh 38 37 36 35`).
* Every cap ≤ 38 fails in under a second.
* The failure is the same each time: `AssertionError: no schedule within 1 temporaries`, raised from the H1 table
  program (`invsqrt_fc2_patch_h1c._sword_g0` → `invsqrt_fw_chiprog.emit`).
* The design is tuned to exactly 39: many stages run at 2–3 clean wires.  Each wire below 39 needs a redesigned stage,
  starting with a 1-temporary H1 program.
* The public lineage already went 39 → 36 for +52 C.  This route is closed.

**ThemBones' post-passes on the public files.**
* Their exact affine audit (`tools/invsqrt_pp_affine.py`, about 50 s) finds:

  | File | Affine sites |
  | --- | ---: |
  | our reproduction of their emit | **19** (19.0 Toffolis; matches their log) |
  | public 37Q `fb9f8e5a` | **0** |
  | public 36Q `19ac00a3` | **0** |

* The public lineage already contains this saving: 37Q has the emit's 1,401.87 Toffolis after paying for 3 fewer wires.
* The post-chain and R91 passes saved only about 3.5 more Toffolis on their file.  R91 is specific to their b312 carry.
* Logs: `affine_pub36_19ac00a3.log`, `affine_pub37_fb9f8e5a.log`, `affine_tb40_emit.log`, `cap38_failure.txt`,
  `verify_repro39_spx1.log`.

## Also checked

* GitHub search (12 December, public API) for new competition repos.
* Nothing above the public 33.632.  The repos with stated scores are 33.62518 (Gloria-Deng), 27.3 (nasir26) and 27.3
  (corcondor, DQI).
* johnlikescarrot only has a target constant of 35.66331.
