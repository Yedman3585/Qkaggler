#!/usr/bin/env python
"""
Improve overall score from 33.29x toward 36x — v4.

REQUIRED KAGGLE INPUTS:
  1. Competition: google-verifiable-quantum-circuit-compilation
  2. Dataset: evgendvorkin/proba-2  (the 33.29x base submission)

STRATEGY:
  The 33.29x solution uses R=9,B=127,C=46 at brot=7 — error_2 is at 20.000 mHa
  (ZERO headroom). No optimizer can improve it.

  But the ahoirg factorization (R=9,B=143,C=42, brot=8) IS in signed gauge and
  already passes verification at 10.14x (with the bad reference builder at J=13).
  By rebuilding with tensorqrom (product-cache circuits), we expect to cut
  angles_T by 40-50%. And if error_2 has headroom below 20 mHa, refit_al can
  push lambda_eff down — which was IMPOSSIBLE on the milestone.

  Phase 0: Reproduce 33.29x baseline from proba-2 dataset
  Phase 1: Measure ahoirg_full.npz metrics (error_2 headroom?)
  Phase 2: Build ahoirg with tensorqrom (± refit_al if headroom exists)
  Phase 3: RM pipeline on ahoirg from scratch (if time permits)
  Assembly: Best dfthcsos + proba-2 invsqrt/dqi
"""
import subprocess, sys, os, json, time, glob, shutil, math, hashlib
from pathlib import Path
import numpy as np

T_START = time.time()
os.chdir('/kaggle/working')

BASELINE_SCORE = 3_355_599_588.3155365
REF_INV = 2_076_774.233715282
REF_DQI = 24_439_463_583_672.93

# Known costs from proba-2 (33.29x submission)
PROBA2_INV_COST = 60769.33
PROBA2_DQI_COST = REF_DQI / 80.15  # derived: overall=33.29, inv=34.17, dfth=13.47 -> dqi=80.15


def elapsed():
    return time.time() - T_START

def remaining():
    return max(0, 9 * 3600 - elapsed())

def compute_overall(dfth_score, inv_cost=PROBA2_INV_COST, dqi_cost=PROBA2_DQI_COST):
    inv = REF_INV / inv_cost
    dqi = REF_DQI / dqi_cost
    dfth = BASELINE_SCORE / dfth_score
    return (inv * dqi * dfth) ** (1/3), inv, dqi, dfth

def run(cmd, label, cwd=None, timeout=None):
    if timeout is None:
        timeout = min(7200, remaining() - 600)
    if timeout <= 0:
        print("SKIP %s: no time left" % label)
        return -1
    print("\n" + "=" * 70)
    print("[%dm] %s" % (elapsed() / 60, label))
    print("CMD: %s" % ' '.join(str(c) for c in cmd))
    print("=" * 70, flush=True)
    t0 = time.time()
    try:
        r = subprocess.run([str(c) for c in cmd], cwd=str(cwd or OPTIMIZER), timeout=timeout)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout)
        rc = -1
    dt = time.time() - t0
    s = "OK" if rc == 0 else "FAILED(%d)" % rc
    print("--- %s [%.1f min] ---" % (s, dt / 60), flush=True)
    return rc

def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


# ============================================================
# SETUP
# ============================================================

print("=== SETUP ===", flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax[cuda12]', 'optax', 'qualtran'], check=False)

REPO = Path('/kaggle/working/Qkaggler')
OPTIMIZER = REPO / 'optimizer'
EXPERIMENTS = OPTIMIZER / 'experiments'

if not REPO.exists():
    clone_url = 'https://github.com/Yedman3585/Qkaggler.git'
    try:
        from kaggle_secrets import UserSecretsClient
        pat = UserSecretsClient().get_secret("GITHUB_PAT")
        if pat:
            clone_url = clone_url.replace('https://', 'https://%s@' % pat)
    except Exception:
        pass
    subprocess.run(['git', 'clone', '--depth', '1', clone_url, str(REPO)], check=True)

# Competition data
COMP = None
for p in [Path('/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation'),
          Path('/kaggle/input/google-verifiable-quantum-circuit-compilation')]:
    if (p / 'verifiers').is_dir():
        COMP = p
        break
if COMP is None:
    hits = glob.glob('/kaggle/input/**/verifiers/dfthcsos/FeMoCo76o113e.fcidump', recursive=True)
    if hits:
        COMP = Path(hits[0]).parents[2]
assert COMP is not None, "Competition data not found!"
os.environ['DFTHC_DATA'] = str(COMP)
print("Competition data:", COMP)

# Starter kit
for p in [REPO / 'optimizer', Path('/kaggle/input')]:
    hits = list(p.glob('**/dfthc/df_thc_sga.py'))
    if hits:
        os.environ['DFTHC_STARTER'] = str(hits[0].parents[1])
        print("Starter kit:", os.environ['DFTHC_STARTER'])
        break

# kickmix
km_path = COMP / 'kickmix' / 'kickmix.so'
assert km_path.exists(), "kickmix not found!"
sys.path.insert(0, str(km_path.parent))
import kickmix as km
print("kickmix loaded:", km.__file__)

# JAX
subprocess.run([sys.executable, '-c', 'import jax; print("JAX devices:", jax.devices())'], check=False)


# ============================================================
# PHASE 0: BASELINE FROM PROBA-2
# ============================================================

print("\n" + "#" * 70)
print("# PHASE 0: Locate proba-2 baseline (33.29x)")
print("#" * 70, flush=True)

PROBA2 = None
for p in [Path('/kaggle/input/proba-2'),
          Path('/kaggle/input/datasets/evgendvorkin/proba-2')]:
    if p.is_dir():
        sub = p / 'SOL_Quantum_Circuit_Atlas_submission (5)'
        if sub.is_dir():
            PROBA2 = sub
            break
        # Maybe the files are directly in the dataset
        if (p / 'invsqrt.kmb').exists():
            PROBA2 = p
            break

if PROBA2 is None:
    hits = glob.glob('/kaggle/input/**/SOL_Quantum_Circuit_Atlas*', recursive=True)
    for h in sorted(hits):
        if Path(h).is_dir() and (Path(h) / 'invsqrt.kmb').exists():
            PROBA2 = Path(h)
            break

if PROBA2 is not None:
    print("proba-2 found:", PROBA2)
    for f in ['invsqrt.kmb', 'dqi.kmb']:
        fp = PROBA2 / f
        if fp.exists():
            print("  %s: %d bytes" % (f, fp.stat().st_size))
    dfth_dir = PROBA2 / 'dfthcsos'
    if dfth_dir.is_dir():
        angle_count = len(list(dfth_dir.glob('angle_k_*.kmb')))
        print("  dfthcsos: submission.npz + %d angle circuits" % angle_count)
else:
    print("WARNING: proba-2 dataset NOT FOUND!")
    print("Add 'evgendvorkin/proba-2' as a dataset input.")

# Also check for user's own datasets as fallback
USER_BASELINE = None
for p in glob.glob('/kaggle/input/**/submission.npz', recursive=True):
    if 'sample_submission' not in p and 'proba' not in p:
        pp = Path(p).parent
        if list(pp.glob('angle_k_*.kmb')):
            USER_BASELINE = pp
            print("Fallback dataset:", pp)
            break


# ============================================================
# PHASE 1: MEASURE AHOIRG METRICS
# ============================================================

print("\n" + "#" * 70)
print("# PHASE 1: Ahoirg factorization metrics")
print("#" * 70, flush=True)

# Search for ahoirg files: repo first, then Kaggle datasets
AHOIRG = None
AHOIRG_CONTINUOUS = None

# Check repo
for name, var in [('ahoirg_full.npz', 'AHOIRG'), ('ahoirg_9x143x42.npz', 'AHOIRG_CONTINUOUS')]:
    p = OPTIMIZER / name
    if p.exists():
        if var == 'AHOIRG':
            AHOIRG = p
        else:
            AHOIRG_CONTINUOUS = p

# Check Kaggle datasets (uploaded as altynkhan/ahoirg-prefitted or similar)
for base in glob.glob('/kaggle/input/**/ahoirg_full.npz', recursive=True):
    if AHOIRG is None:
        AHOIRG = Path(base)
for base in glob.glob('/kaggle/input/**/9x143x42.npz', recursive=True):
    if AHOIRG_CONTINUOUS is None:
        AHOIRG_CONTINUOUS = Path(base)
for base in glob.glob('/kaggle/input/**/ahoirg_9x143x42.npz', recursive=True):
    if AHOIRG_CONTINUOUS is None:
        AHOIRG_CONTINUOUS = Path(base)

print("ahoirg_full.npz:", AHOIRG or "NOT FOUND")
print("ahoirg_continuous:", AHOIRG_CONTINUOUS or "NOT FOUND")

if AHOIRG is None and AHOIRG_CONTINUOUS is None:
    print("ERROR: No ahoirg files found!")
    print("Upload ahoirg dataset: kaggle datasets create -p Qkaggler/optimizer/ahoirg_dataset")
    print("Then add 'altynkhan/ahoirg-prefitted' as a dataset input.")

assert AHOIRG is not None, "ahoirg_full.npz not found! Upload it as a Kaggle dataset."

with np.load(str(AHOIRG)) as z:
    R, B, C = z['W'].shape
    brot_a = int(z['brot'])
    words_a = z['angle_words']
    N_a = z['U'].shape[2]
    print("ahoirg_full.npz: R=%d B=%d C=%d N=%d brot=%d" % (R, B, C, N_a, brot_a))
    print("  n_rows=%d  word_cols=%d  word_range=[%d, %d]" % (R*B+N_a, words_a.shape[1], words_a.min(), words_a.max()))
    top = (words_a >> (brot_a - 1)) & 1
    sec = (words_a >> (brot_a - 2)) & 1
    bad = (top != sec).sum()
    print("  Signed gauge: %s (%d violations)" % ("PASS" if bad == 0 else "FAIL", bad))
    assert bad == 0, "Cannot use tensorqrom without signed gauge!"

# Measure error_2 and lambda_eff
measure_py = Path('/kaggle/working/_measure.py')
measure_py.write_text("""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[2])
sys.path.insert(0, sys.argv[2] + '/verifier')
import refit_weights as rw
path = sys.argv[1]
with np.load(path) as z:
    data = {k: np.array(z[k]) for k in z.files}
brot = int(data.get('brot', 8))
m = rw.official(data, brot)
print('METRICS', json.dumps(m))
e2 = m['error_2'] * 1000
headroom = 20.0 - e2
print('error_2    = %.4f mHa' % e2)
print('error_1    = %.4f mHa' % (m['error_1']*1000))
print('lambda_eff = %.4f' % m['lambda_eff'])
print('Lambda     = %.4f' % m['Lambda'])
print('E_gap      = %.6f' % m['E_gap'])
print('headroom   = %.4f mHa' % headroom)
if headroom > 0.5:
    print('VERDICT: GOOD HEADROOM for refit_al')
elif headroom > 0:
    print('VERDICT: MARGINAL headroom')
else:
    print('VERDICT: NO HEADROOM')
""")
print("\n--- Measuring ahoirg error_2 ---", flush=True)
rc_m = subprocess.run([sys.executable, '-u', str(measure_py), str(AHOIRG), str(OPTIMIZER)],
                      cwd=str(OPTIMIZER), timeout=600)


# ============================================================
# PHASE 2: BUILD WITH TENSORQROM
# ============================================================

print("\n" + "#" * 70)
print("# PHASE 2: Build ahoirg with tensorqrom")
print("#" * 70, flush=True)

# 2a: Direct build with tensorqrom
OUT_T = Path('/kaggle/working/ahoirg_tensor')
RES_T = Path('/kaggle/working/result_tensor.json')

rc2a = run([
    sys.executable, '-u', 'build.py',
    str(AHOIRG), str(OUT_T),
    '--brot', str(brot_a),
    '--qrom', 'tensor',
    '--shots', '64',
    '--json', str(RES_T),
], 'build ahoirg tensorqrom', timeout=min(3600, remaining() - 4800))

best_dfth = None  # (score, path_to_submission_dir)
all_results = []

if rc2a == 0 and RES_T.exists():
    r = json.loads(RES_T.read_text())
    if 'error' not in r:
        imp = BASELINE_SCORE / r['score']
        ov, _, _, _ = compute_overall(r['score'])
        print("\n  TENSORQROM: score=%s  %.2fx  le=%.2f  T=%s  Q=%s  ang_T=%s  e2=%.3f mHa  overall=%.2fx" % (
            format(r['score'], ',.0f'), imp, r.get('lambda_eff',0), r.get('toffoli','?'),
            r.get('qubits','?'), r.get('angles_toffoli','?'), r.get('error_2_mHa',0), ov))
        all_results.append(('tensorqrom', r, OUT_T))
        best_dfth = (r['score'], OUT_T)
    else:
        print("  REJECTED:", r.get('error'))

# 2b: Try refit_al if error_2 has headroom
if all_results and all_results[-1][1].get('error_2_mHa', 20) < 19.0 and remaining() > 3600:
    print("\n--- Headroom exists! Running refit_al ---", flush=True)
    REFIT_NPZ = Path('/kaggle/working/ahoirg_refit.npz')
    rc_rf = run([
        sys.executable, '-u', str(OPTIMIZER / 'refit_al.py'),
        str(AHOIRG), str(REFIT_NPZ),
        '--target', '19.90',
        '--margin', '0.001',
        '--outer', '200',
        '--inner', '3000',
        '--rounds', '3',
    ], 'refit_al on ahoirg', timeout=min(3600, remaining() - 2400))

    if rc_rf == 0 and REFIT_NPZ.exists():
        OUT_RF = Path('/kaggle/working/ahoirg_refit_tensor')
        RES_RF = Path('/kaggle/working/result_refit.json')
        rc_rfb = run([
            sys.executable, '-u', 'build.py',
            str(REFIT_NPZ), str(OUT_RF),
            '--brot', str(brot_a),
            '--qrom', 'tensor',
            '--shots', '64',
            '--json', str(RES_RF),
        ], 'rebuild tensorqrom after refit', timeout=min(3600, remaining() - 1200))

        if rc_rfb == 0 and RES_RF.exists():
            r2 = json.loads(RES_RF.read_text())
            if 'error' not in r2:
                imp = BASELINE_SCORE / r2['score']
                ov, _, _, _ = compute_overall(r2['score'])
                print("\n  REFIT+TENSOR: score=%s  %.2fx  le=%.2f  T=%s  Q=%s  e2=%.3f mHa  overall=%.2fx" % (
                    format(r2['score'], ',.0f'), imp, r2.get('lambda_eff',0), r2.get('toffoli','?'),
                    r2.get('qubits','?'), r2.get('error_2_mHa',0), ov))
                all_results.append(('refit+tensor', r2, OUT_RF))
                if best_dfth is None or r2['score'] < best_dfth[0]:
                    best_dfth = (r2['score'], OUT_RF)
                    print("  *** NEW BEST ***")

elif all_results:
    e2 = all_results[-1][1].get('error_2_mHa', 20)
    print("\n  error_2 = %.2f mHa — %s" % (e2,
        "tight, skipping refit_al" if e2 >= 19.0 else "checking..."))

# 2c: Also try fourqrom if time
if remaining() > 2400:
    OUT_F = Path('/kaggle/working/ahoirg_four')
    RES_F = Path('/kaggle/working/result_four.json')
    rc_f = run([
        sys.executable, '-u', 'build.py',
        str(AHOIRG), str(OUT_F),
        '--brot', str(brot_a),
        '--qrom', 'four',
        '--shots', '64',
        '--json', str(RES_F),
    ], 'build ahoirg fourqrom', timeout=min(2400, remaining() - 1200))

    if rc_f == 0 and RES_F.exists():
        r3 = json.loads(RES_F.read_text())
        if 'error' not in r3:
            imp = BASELINE_SCORE / r3['score']
            ov, _, _, _ = compute_overall(r3['score'])
            print("\n  FOURQROM: score=%s  %.2fx  le=%.2f  T=%s  Q=%s  ang_T=%s  overall=%.2fx" % (
                format(r3['score'], ',.0f'), imp, r3.get('lambda_eff',0), r3.get('toffoli','?'),
                r3.get('qubits','?'), r3.get('angles_toffoli','?'), ov))
            all_results.append(('fourqrom', r3, OUT_F))
            if best_dfth is None or r3['score'] < best_dfth[0]:
                best_dfth = (r3['score'], OUT_F)
                print("  *** NEW BEST ***")


# ============================================================
# PHASE 3: RM PIPELINE (if time permits)
# ============================================================

if remaining() > 5400 and AHOIRG_CONTINUOUS.exists():
    print("\n" + "#" * 70)
    print("# PHASE 3: RM pipeline on ahoirg from continuous")
    print("#" * 70, flush=True)

    RM_DIR = Path('/kaggle/working/rm_pipeline')
    RM_DIR.mkdir(parents=True, exist_ok=True)
    ROUNDED_RM = RM_DIR / 'rounded_rm.npz'

    rc_rm1 = run([
        sys.executable, '-u', str(EXPERIMENTS / 'quantize_rm.py'),
        str(AHOIRG_CONTINUOUS), str(ROUNDED_RM),
        '--brot', '8',
        '--lbfgs-until', '0.5',
        '--codes', '0:1:3-14',
    ], 'quantize_rm (RM codes)', timeout=min(3600, remaining() - 3000))

    if rc_rm1 == 0 and ROUNDED_RM.exists():
        RM_RESULT = RM_DIR / 'result'
        rc_rm2 = run([
            sys.executable, '-u', str(EXPERIMENTS / 'finish_rm.py'),
            str(ROUNDED_RM), str(RM_RESULT),
            '--brot', '8',
            '--target', '19.90',
            '--outer', '200',
            '--inner', '3000',
            '--trials', '6',
            '--shots', '64',
        ], 'finish_rm (refine+refit+build)', timeout=min(4800, remaining() - 600))

        rm_json = RM_RESULT / 'result.json'
        if rc_rm2 == 0 and rm_json.exists():
            r4 = json.loads(rm_json.read_text())
            imp = BASELINE_SCORE / r4['score']
            ov, _, _, _ = compute_overall(r4['score'])
            print("\n  RM: score=%s  %.2fx  le=%.2f  ang_T=%s  overall=%.2fx" % (
                format(r4['score'], ',.0f'), imp, r4.get('lambda_eff',0),
                r4.get('angles_toffoli','?'), ov))
            all_results.append(('rm_pipeline', r4, RM_RESULT / 'submission'))
            if best_dfth is None or r4['score'] < best_dfth[0]:
                best_dfth = (r4['score'], RM_RESULT / 'submission')
                print("  *** NEW BEST ***")
else:
    skip_reason = "no time" if remaining() <= 5400 else "ahoirg_continuous not found"
    print("\nSKIP Phase 3: %s (%.0f min left)" % (skip_reason, remaining()/60))


# ============================================================
# ASSEMBLY
# ============================================================

print("\n" + "#" * 70)
print("# FINAL ASSEMBLY")
print("#" * 70, flush=True)

# Summary of all results
print("\n--- All dfthcsos results ---")
proba2_score = 249055638.42
proba2_imp = BASELINE_SCORE / proba2_score
print("  %-20s: score=%15s  %.2fx" % ("proba-2 (baseline)", format(proba2_score, ',.0f'), proba2_imp))
for label, r, _ in all_results:
    imp = BASELINE_SCORE / r['score']
    print("  %-20s: score=%15s  %.2fx  le=%.2f  e2=%.3f" % (
        label, format(r['score'], ',.0f'), imp, r.get('lambda_eff',0), r.get('error_2_mHa',0)))

# Decision
use_improved = best_dfth is not None and best_dfth[0] < proba2_score
final = Path('/kaggle/working/submission')
if final.exists():
    shutil.rmtree(final)

if use_improved:
    best_score, best_dir = best_dfth
    print("\nUSING IMPROVED dfthcsos: %.2fx (vs proba-2 %.2fx)" % (
        BASELINE_SCORE / best_score, proba2_imp))
    final.mkdir(parents=True)

    # dfthcsos from our build
    dfth_dst = final / 'dfthcsos' / 'submission'
    dfth_dst.mkdir(parents=True)
    for f in best_dir.iterdir():
        if f.suffix in ('.npz', '.kmb'):
            shutil.copy2(str(f), str(dfth_dst / f.name))

    # invsqrt + dqi from proba-2 or best available
    for track, fname in [('invsqrt', 'invsqrt.kmb'), ('dqi', 'dqi.kmb')]:
        src = None
        if PROBA2 and (PROBA2 / fname).exists():
            src = PROBA2 / fname
        else:
            # Search all inputs
            hits = sorted(glob.glob('/kaggle/input/**/%s' % fname, recursive=True))
            # Prefer non-sample
            for h in hits:
                if 'sample_submission' not in h:
                    src = Path(h)
                    break
            if src is None and hits:
                src = Path(hits[0])
        if src:
            shutil.copy2(str(src), str(final / fname))
            print("  %s: %s (%d bytes)" % (track, src, src.stat().st_size))
else:
    print("\nUSING PROBA-2 BASELINE (33.29x)")
    if PROBA2:
        for item in PROBA2.iterdir():
            dst = final / item.name
            if item.is_dir():
                shutil.copytree(str(item), str(dst))
            else:
                shutil.copy2(str(item), str(dst))
    else:
        print("ERROR: No proba-2 and no improvement!")
        # Last resort: use sample submission
        sample = COMP / 'sample_submission'
        if sample.is_dir():
            for item in sample.iterdir():
                dst = final / item.name
                if item.is_dir():
                    shutil.copytree(str(item), str(dst))
                else:
                    shutil.copy2(str(item), str(dst))

# Create ZIP
zip_path = Path('/kaggle/working/submission.zip')
if zip_path.exists():
    zip_path.unlink()
import zipfile
with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
    for root, dirs, files in os.walk(str(final)):
        for f in files:
            fpath = os.path.join(root, f)
            arcname = os.path.relpath(fpath, str(final))
            zf.write(fpath, arcname)

print("\nSubmission ZIP: %s" % zip_path)
total = 0
with zipfile.ZipFile(str(zip_path)) as zf:
    for info in sorted(zf.infolist(), key=lambda x: x.filename):
        print("  %-55s %12d" % (info.filename, info.file_size))
        total += info.file_size
print("  TOTAL: %.1f MB (zip: %.1f MB)" % (total/1e6, zip_path.stat().st_size/1e6))

# Overall estimate
if use_improved:
    ov, inv, dqi, dfth = compute_overall(best_dfth[0])
    print("\n" + "=" * 70)
    print("  ESTIMATED OVERALL: %.2fx" % ov)
    print("    invsqrt:  %.2fx" % inv)
    print("    dqi:      %.2fx" % dqi)
    print("    dfthcsos: %.2fx (improved from %.2fx)" % (dfth, proba2_imp))
    print("=" * 70)
else:
    print("\n" + "=" * 70)
    print("  ESTIMATED OVERALL: ~33.29x (proba-2 baseline)")
    print("  Next steps: improve invsqrt (34->42x) or find new dfthcsos factorization")
    print("=" * 70)

print("\nTotal runtime: %.1f min" % (elapsed() / 60))
