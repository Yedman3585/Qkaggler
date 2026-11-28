#!/usr/bin/env python
"""
╔══════════════════════════════════════════════════════════════════╗
║  RM Pipeline for dfthcsos track                                 ║
║  Factorization: original ahoirg 9×143×42                        ║
║                                                                  ║
║  Pipeline:                                                       ║
║    quantize_rm.py  → progressive rounding + RM codes             ║
║    finish_rm.py    → refine + refit_al + rmcode.build + verify   ║
║                                                                  ║
║  Current best: 10.14×  |  Target: 15-20×                        ║
║  Expected runtime: 2-3 hours on Kaggle T4 GPU                   ║
╚══════════════════════════════════════════════════════════════════╝

Два главных улучшения над стандартным пайплайном:
1. refit_al (Augmented Lagrangian) — толкает error_2 до 19.98 mHa,
   отдавая весь бюджет ошибки на снижение lambda_eff
   (стандартный refit_weights останавливается на kink E_gap)
2. RM(1,4) коды на bit 0 колонок 15-74 → меньше Toffoli в ANGLE circuits
   (каждый блок из 16 адресов: bit 0 = аффинная функция 4 младших адрес-битов)

Fallback: если RM-коды не проходят порог error_2 → запуск без кодов.
"""

import subprocess, sys, os, json, time, glob, shutil
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ — менять здесь
# ═══════════════════════════════════════════════════════════════

BROT = 8

# Вариант 1 (рекомендуемый): RM(1,4) на bit 0 колонок 15-74
# Снижает Toffoli в ANGLE circuits на 20-40%
CODES = '0:1:3-14'

# Вариант 2 (безопасный): без кодов — больше Toffoli, но гарантированно проходит error_2
# CODES = ''

# Вариант 3 (агрессивный): RM(1,4) на bit 0 + RM(2,4) на bit 1
# Больше экономия Toffoli, но выше риск error_2 > 20 mHa
# CODES = '0:1:3-14,1:2:3-14'

LBFGS_UNTIL = 0.3    # L-BFGS для ранних стадий (пока ≤30% углов заморожено)
TARGET_MHA  = 19.98   # Целевой error_2 в mHa (порог: 20.0)
OUTER       = 200     # AL внешних итераций (max, обычно сходится раньше)
INNER       = 3000    # L-BFGS внутренних итераций (max)
ROUNDS      = 6       # Раундов refine (column rotations + offset optimization)
TRIALS      = 6       # Попыток оптимизации при сборке circuits
SHOTS       = 64      # Шотов на адрес при верификации
FALLBACK    = True    # Если coded run не пройдёт — перезапуск без кодов

# GitHub (если репо приватное, добавь GITHUB_PAT в Kaggle Secrets)
REPO_URL = 'https://github.com/Yedman3585/Qkaggler.git'

# ═══════════════════════════════════════════════════════════════
# SETUP
# ═══════════════════════════════════════════════════════════════

os.chdir('/kaggle/working')
print(f"Python: {sys.version}")
print(f"Config: brot={BROT}, codes='{CODES}', target={TARGET_MHA} mHa")
print(f"        lbfgs_until={LBFGS_UNTIL}, outer={OUTER}, inner={INNER}")
print(f"        rounds={ROUNDS}, trials={TRIALS}, shots={SHOTS}")

# --- Install JAX + optax ---
print("\n=== Installing JAX + optax ===", flush=True)
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q',
     'jax[cuda12]', 'optax'],
    check=True
)
# Verify JAX sees GPU
subprocess.run(
    [sys.executable, '-c',
     'import jax; devs = jax.devices(); print(f"JAX devices: {devs}"); '
     'assert any(d.platform == "gpu" for d in devs), "No GPU!"'],
    check=True
)

# --- Clone repo ---
REPO_DIR = Path('/kaggle/working/Qkaggler')
OPTIMIZER = REPO_DIR / 'optimizer'
EXPERIMENTS = OPTIMIZER / 'experiments'

if not REPO_DIR.exists():
    print("\n=== Cloning Qkaggler ===", flush=True)
    clone_url = REPO_URL
    # Try with PAT from Kaggle Secrets (for private repos)
    try:
        from kaggle_secrets import UserSecretsClient
        pat = UserSecretsClient().get_secret("GITHUB_PAT")
        if pat:
            clone_url = REPO_URL.replace('https://', f'https://{pat}@')
            print("  Using PAT from Kaggle Secrets")
    except Exception:
        print("  No PAT found, cloning public repo")
    r = subprocess.run(['git', 'clone', '--depth', '1', clone_url, str(REPO_DIR)])
    if r.returncode != 0:
        print("WARNING: git clone failed — checking if repo was uploaded as dataset")
        # Fallback: check /kaggle/input for the repo
        hits = glob.glob('/kaggle/input/**/optimizer/experiments/quantize_rm.py', recursive=True)
        if hits:
            src = Path(hits[0]).parents[2]
            print(f"  Found repo at {src}")
            shutil.copytree(str(src), str(REPO_DIR))
        else:
            raise RuntimeError("Cannot find Qkaggler repo. Upload as dataset or fix PAT.")

assert EXPERIMENTS.exists(), f"experiments/ not found at {EXPERIMENTS}"
assert (EXPERIMENTS / 'quantize_rm.py').exists(), "quantize_rm.py not found"
assert (EXPERIMENTS / 'finish_rm.py').exists(), "finish_rm.py not found"

# --- Find competition data ---
print("\n=== Locating competition data ===", flush=True)
COMP_DATA = None
for p in [
    Path('/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation'),
    Path('/kaggle/input/google-verifiable-quantum-circuit-compilation'),
]:
    if (p / 'verifiers').is_dir():
        COMP_DATA = p
        break
if COMP_DATA is None:
    # Search recursively
    hits = glob.glob('/kaggle/input/**/verifiers/dfthcsos/FeMoCo76o113e.fcidump', recursive=True)
    if hits:
        COMP_DATA = Path(hits[0]).parents[2]
assert COMP_DATA is not None, "Competition data not found! Add it as a Kaggle dataset."
print(f"  Competition data: {COMP_DATA}")
print(f"  kickmix.so: {(COMP_DATA / 'kickmix' / 'kickmix.so').exists()}")

os.environ['DFTHC_DATA'] = str(COMP_DATA)

# --- Find ahoirg factorization ---
print("\n=== Locating ahoirg factorization ===", flush=True)
INPUT_NPZ = None
search_paths = [
    str(OPTIMIZER / 'ahoirg_9x143x42.npz'),
    *sorted(glob.glob('/kaggle/input/**/ahoirg*9x143*42*.npz', recursive=True)),
    *sorted(glob.glob('/kaggle/input/**/ahoirg*.npz', recursive=True)),
    *sorted(glob.glob('/kaggle/working/**/ahoirg*.npz', recursive=True)),
]
for p in search_paths:
    if os.path.isfile(p):
        INPUT_NPZ = p
        break
assert INPUT_NPZ is not None, (
    "ahoirg_9x143x42.npz not found! "
    "Upload it as a Kaggle dataset or ensure it's in the repo."
)
print(f"  Input: {INPUT_NPZ}")

# Verify input structure
import numpy as np
with np.load(INPUT_NPZ) as z:
    keys = sorted(z.files)
    print(f"  Keys: {keys}")
    assert 'U' in z.files and 'W' in z.files, f"Missing U or W. Keys: {keys}"
    U_shape, W_shape = z['U'].shape, z['W'].shape
    R, B, N = U_shape
    C = W_shape[2]
    print(f"  Shape: R={R}, B={B}, N={N}, C={C}  ({R}×{B}×{C})")
    print(f"  Two-body rows: {R*B}, Word columns: {N-1}")
    print(f"  Coded columns: {5*3} to {5*14+4} (batches 3-14 out of {(N-1)//5})" if CODES else "  No RM codes")


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════

def run(cmd, label, cwd=None):
    """Run a subprocess, print timing, fail loudly."""
    print(f"\n{'='*70}")
    print(f"STEP: {label}")
    print(f"CMD:  {' '.join(str(c) for c in cmd)}")
    print(f"{'='*70}", flush=True)
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], cwd=str(cwd or EXPERIMENTS))
    elapsed = time.time() - t0
    status = "OK" if r.returncode == 0 else f"FAILED (exit {r.returncode})"
    print(f"\n--- {status}: {label} [{elapsed/60:.1f} min] ---", flush=True)
    return r.returncode, elapsed


def run_pipeline(codes_str, out_dir, label_prefix=""):
    """Run the full RM pipeline. Returns (success, result_dict, total_time)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rounded = str(out / 'rounded_rm.npz')
    t_total = time.time()

    # --- Step 1: quantize_rm.py ---
    cmd = [
        sys.executable, '-u', 'quantize_rm.py',
        INPUT_NPZ, rounded,
        '--brot', str(BROT),
        '--lbfgs-until', str(LBFGS_UNTIL),
        '--lbfgs-iters', '1500',
        '--stage-steps', '1500',
        '--final-steps', '4000',
    ]
    if codes_str:
        cmd.extend(['--codes', codes_str])
        # --open only helps with higher bit codes (bit 1+)
        if any(item.split(':')[0] != '0' for item in codes_str.split(',') if item):
            cmd.append('--open')

    rc, t1 = run(cmd, f'{label_prefix}quantize_rm (brot={BROT}, codes="{codes_str}")')
    if rc != 0:
        return False, {'error': 'quantize_rm failed'}, time.time() - t_total

    # Quick check of quantized output
    with np.load(rounded) as z:
        print(f"\nQuantized: words {z['words'].shape}, w {z['w'].shape}")
        if 'codes' in z.files:
            deg = z['codes']
            coded_cols = int((deg > 0).any(axis=1).sum())
            print(f"  RM-coded columns: {coded_cols}/{deg.shape[0]}")

    # --- Step 2: finish_rm.py ---
    cmd = [
        sys.executable, '-u', 'finish_rm.py',
        rounded, str(out),
        '--brot', str(BROT),
        '--target', str(TARGET_MHA),
        '--rounds', str(ROUNDS),
        '--outer', str(OUTER),
        '--inner', str(INNER),
        '--trials', str(TRIALS),
        '--shots', str(SHOTS),
    ]
    rc, t2 = run(cmd, f'{label_prefix}finish_rm (refine → refit_al → build → verify)')
    total_time = time.time() - t_total

    # --- Check results ---
    result_path = out / 'result.json'
    if result_path.exists():
        res = json.loads(result_path.read_text())
        return True, res, total_time
    else:
        # Check for rejection details
        for f in ['refined.npz', 'refit_al.npz']:
            p = out / f
            if p.exists():
                print(f"  {f} exists ({p.stat().st_size:,} bytes)")
        return False, {'error': 'no result.json (build rejected or refit infeasible)'}, total_time


BASELINE_SCORE = 3_355_599_588.3155365

def report(res, total_time, label=""):
    """Pretty-print the results."""
    if 'error' in res:
        print(f"\n{'='*70}")
        print(f"  {label}FAILED: {res['error']}")
        print(f"{'='*70}")
        return
    improvement = BASELINE_SCORE / res['score']
    print(f"\n{'='*70}")
    print(f"  {label}SUCCESS!")
    print(f"  Score:       {res['score']:>15,.0f}")
    print(f"  Improvement: {improvement:>15.2f}×")
    print(f"  lambda_eff:  {res['lambda_eff']:>15.4f}")
    print(f"  error_1:     {res.get('error_1_mHa', '?'):>12} mHa  (threshold: 20.0)")
    print(f"  error_2:     {res.get('error_2_mHa', '?'):>12} mHa  (threshold: 20.0)")
    print(f"  Toffoli:     {res.get('toffoli', '?'):>15,}")
    print(f"  Qubits:      {res.get('qubits', '?'):>15}")
    print(f"  Angles T:    {res.get('angles_toffoli', '?'):>15,}")
    print(f"  Time:        {total_time/60:>12.1f} min")
    print(f"{'='*70}")


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

OUT_CODED   = Path('/kaggle/working/rm_coded')
OUT_UNCODED = Path('/kaggle/working/rm_uncoded')

pipeline_start = time.time()
best_result = None
best_improvement = 0.0
best_submission = None

# --- Run 1: With RM codes ---
if CODES:
    print(f"\n{'#'*70}")
    print(f"# RUN 1: RM-coded pipeline (codes='{CODES}')")
    print(f"{'#'*70}")

    success, res, t = run_pipeline(CODES, OUT_CODED, label_prefix="[coded] ")
    report(res, t, label="[coded] ")

    if success:
        improvement = BASELINE_SCORE / res['score']
        if improvement > best_improvement:
            best_result, best_improvement, best_submission = res, improvement, OUT_CODED / 'submission'

# --- Run 2: Fallback without codes ---
if FALLBACK and (not CODES or best_result is None):
    print(f"\n{'#'*70}")
    if CODES and best_result is None:
        print(f"# RUN 2: FALLBACK — coded run failed, trying without codes")
    else:
        print(f"# RUN: Uncoded pipeline (no RM codes)")
    print(f"{'#'*70}")

    success, res, t = run_pipeline('', OUT_UNCODED, label_prefix="[uncoded] ")
    report(res, t, label="[uncoded] ")

    if success:
        improvement = BASELINE_SCORE / res['score']
        if improvement > best_improvement:
            best_result, best_improvement, best_submission = res, improvement, OUT_UNCODED / 'submission'

# If coded succeeded but let's also try uncoded to compare (time permitting)
elif CODES and best_result is not None and (time.time() - pipeline_start) < 4 * 3600:
    remaining = 9 * 3600 - (time.time() - pipeline_start)
    if remaining > 2 * 3600:
        print(f"\n{'#'*70}")
        print(f"# BONUS RUN: Uncoded pipeline for comparison ({remaining/3600:.1f}h remaining)")
        print(f"{'#'*70}")

        success, res, t = run_pipeline('', OUT_UNCODED, label_prefix="[uncoded] ")
        report(res, t, label="[uncoded] ")

        if success:
            improvement = BASELINE_SCORE / res['score']
            if improvement > best_improvement:
                best_result, best_improvement, best_submission = res, improvement, OUT_UNCODED / 'submission'
                print(f"\n*** Uncoded run was BETTER: {improvement:.2f}× vs coded ***")


# ═══════════════════════════════════════════════════════════════
# PREPARE SUBMISSION
# ═══════════════════════════════════════════════════════════════

total_elapsed = time.time() - pipeline_start
print(f"\n{'='*70}")
print(f"TOTAL TIME: {total_elapsed/60:.1f} min ({total_elapsed/3600:.2f} hours)")
print(f"{'='*70}")

if best_submission and best_submission.exists():
    # Create submission zip
    sub_zip = '/kaggle/working/submission_rm.zip'
    # The submission dir should contain: submission.npz + *.kmb files
    files = list(best_submission.rglob('*'))
    print(f"\nSubmission directory: {best_submission}")
    print(f"  Files: {len(files)}")
    for f in sorted(files):
        if f.is_file():
            print(f"    {f.name} ({f.stat().st_size:,} bytes)")

    # Also copy to the standard submission location for auto-scoring
    final_sub = Path('/kaggle/working/submission')
    if final_sub.exists():
        shutil.rmtree(final_sub)
    shutil.copytree(str(best_submission), str(final_sub))

    print(f"\n{'='*70}")
    print(f"BEST RESULT: {best_improvement:.2f}× improvement")
    print(f"  Submission at: {final_sub}")
    print(f"  Score: {best_result['score']:,.0f}")
    print(f"{'='*70}")
else:
    print("\n*** NO VALID SUBMISSION PRODUCED ***")
    print("Check error logs above.")
    print("Possible fixes:")
    print("  1. Try CODES = '' (no RM codes)")
    print("  2. Lower TARGET_MHA (e.g. 19.90)")
    print("  3. Increase ROUNDS or OUTER")
