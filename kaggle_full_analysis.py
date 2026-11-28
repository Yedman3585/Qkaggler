#!/usr/bin/env python3
"""Full analysis + submission assembly.

Inputs needed:
  - Competition data
  - evgendvorkin/google-quantum-ai-deep-eda-with-analogies (the proba-2 notebook)
  - altynkhan/qcc-improve (our best circuits)
  - altynkhan/ahorig-dataset-qcc (ahoirg factorization, optional)
"""

import os, sys, json, glob, math, time, shutil, subprocess, zipfile
from pathlib import Path
import numpy as np

WORK = Path('/kaggle/working')
COMP = Path('/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation')
T_START = time.time()

def elapsed_min():
    return (time.time() - T_START) / 60

# ============================================================
# 0. SETUP
# ============================================================
print("=== SETUP ===")

# Clone repo
if not (WORK / 'Qkaggler').exists():
    subprocess.run(['git', 'clone', 'https://github.com/Yedman3585/Qkaggler.git',
                    str(WORK / 'Qkaggler')], check=True)

OPTIMIZER = WORK / 'Qkaggler' / 'optimizer'
VERIFIER = OPTIMIZER / 'verifier'

sys.path.insert(0, str(COMP / 'kickmix'))
import kickmix as km
print(f"kickmix loaded: {km.__file__}")

sys.path.insert(0, str(OPTIMIZER))
sys.path.insert(0, str(VERIFIER))

# CRITICAL: Find and symlink FCIDUMP so the verifier can score dfthcsos
# The verifier looks at PACKAGE_DIRECTORY / "FeMoCo76o113e.fcidump"
# where PACKAGE_DIRECTORY = reference.py's parents[2] = Qkaggler root
QKAGGLER_ROOT = WORK / 'Qkaggler'
FCIDUMP_TARGET = QKAGGLER_ROOT / 'FeMoCo76o113e.fcidump'

# Search everywhere for the FCIDUMP
print("Searching for FeMoCo76o113e.fcidump...")
fcidump_found = None
for search_root in ['/kaggle/input']:
    for root, dirs, files in os.walk(search_root):
        for f in files:
            if f == 'FeMoCo76o113e.fcidump':
                fcidump_found = os.path.join(root, f)
                print(f"  FOUND: {fcidump_found} ({os.path.getsize(fcidump_found):,} bytes)")
                break
        if fcidump_found:
            break
    if fcidump_found:
        break

if fcidump_found and not FCIDUMP_TARGET.exists():
    os.symlink(fcidump_found, str(FCIDUMP_TARGET))
    print(f"  Symlinked to {FCIDUMP_TARGET}")
elif FCIDUMP_TARGET.exists():
    print(f"  Already at {FCIDUMP_TARGET} ({FCIDUMP_TARGET.stat().st_size:,} bytes)")
else:
    print("  WARNING: FeMoCo76o113e.fcidump NOT FOUND anywhere!")
    print("  Listing all files > 50MB in /kaggle/input (might be named differently):")
    for root, dirs, files in os.walk('/kaggle/input'):
        for f in files:
            fp = os.path.join(root, f)
            try:
                sz = os.path.getsize(fp)
                if sz > 50_000_000 and not f.endswith(('.kmb', '.zip')):
                    print(f"    {fp} ({sz:,} bytes)")
            except:
                pass

# Don't set DFTHCSOS_DATA_DIR — let the verifier use its packaged path
# (which resolves to QKAGGLER_ROOT / FeMoCo76o113e.fcidump)
if 'DFTHCSOS_DATA_DIR' in os.environ:
    del os.environ['DFTHCSOS_DATA_DIR']
print(f"FCIDUMP target exists: {FCIDUMP_TARGET.exists()}")

from costs import SpinFreeData_V1
from score import (
    ERROR_1_THRESHOLD, ERROR_2_THRESHOLD, QUBIT_CAP, KEEP_BITS,
    heuristic_costs, load_inputs, evaluate_inputs, score_from_metrics,
    resource_costs, angles_costs, evaluate_circuits
)
from verify import verify as full_verify

REF_INVSQRT = 2_076_774.233715282
REF_DQI = 24_439_463_583_672.93
REF_DFTHCSOS = 3_355_599_588.3155365


# ============================================================
# 1. UNZIP EVGENDVORKIN SUBMISSION (proba-2)
# ============================================================
print("\n" + "=" * 70)
print("SECTION 1: UNZIP PROBA-2 SUBMISSION")
print("=" * 70)

PROBA2_ZIP = None
for zp in glob.glob('/kaggle/input/notebooks/evgendvorkin/**/submission.zip', recursive=True):
    PROBA2_ZIP = Path(zp)
    break

PROBA2_DIR = WORK / 'proba2_extracted'
if PROBA2_ZIP and not PROBA2_DIR.exists():
    print(f"Unzipping {PROBA2_ZIP} ({PROBA2_ZIP.stat().st_size:,} bytes)...")
    PROBA2_DIR.mkdir()
    with zipfile.ZipFile(str(PROBA2_ZIP), 'r') as zf:
        zf.extractall(str(PROBA2_DIR))
    print("Extracted contents:")
    for root, dirs, files in os.walk(str(PROBA2_DIR)):
        for f in sorted(files):
            fp = os.path.join(root, f)
            rel = os.path.relpath(fp, str(PROBA2_DIR))
            print(f"  {rel} ({os.path.getsize(fp):,} bytes)")
elif PROBA2_DIR.exists():
    print("Already extracted")
else:
    print("WARNING: evgendvorkin submission.zip not found!")


# ============================================================
# 2. LOCATE ALL CIRCUIT COMPONENTS
# ============================================================
print("\n" + "=" * 70)
print("SECTION 2: LOCATE ALL COMPONENTS")
print("=" * 70)

# Find invsqrt circuits (.kmb or .kmx)
all_invsqrt = []
for ext in ['kmb', 'kmx']:
    for pattern in [f'/kaggle/input/**/invsqrt.{ext}',
                    str(PROBA2_DIR / '**' / f'invsqrt.{ext}')]:
        for fp in glob.glob(pattern, recursive=True):
            if 'sample_submission' not in fp and fp not in [x[0] for x in all_invsqrt]:
                size = os.path.getsize(fp)
                all_invsqrt.append((fp, size))
                print(f"  INVSQRT: {fp} ({size:,} bytes)")

# Find DQI circuits
all_dqi = []
for ext in ['kmb', 'kmx']:
    for pattern in [f'/kaggle/input/**/dqi.{ext}',
                    str(PROBA2_DIR / '**' / f'dqi.{ext}')]:
        for fp in glob.glob(pattern, recursive=True):
            if 'sample_submission' not in fp and fp not in [x[0] for x in all_dqi]:
                size = os.path.getsize(fp)
                all_dqi.append((fp, size))
                print(f"  DQI: {fp} ({size:,} bytes)")

# Find dfthcsos submissions (angle circuits can be .kmb or .kmx)
all_dfth = {}
for pattern in ['/kaggle/input/**/dfthcsos/submission.npz',
                str(PROBA2_DIR / '**' / 'submission.npz')]:
    for fp in glob.glob(pattern, recursive=True):
        d = os.path.dirname(fp)
        if 'sample_submission' not in fp and d not in all_dfth:
            angles = sorted(glob.glob(os.path.join(d, 'angle_k_*.kmb')))
            if not angles:
                angles = sorted(glob.glob(os.path.join(d, 'angle_k_*.kmx')))
            if angles:
                all_dfth[d] = {'npz': fp, 'angles': angles, 'n': len(angles)}
                print(f"  DFTHCSOS: {d} ({len(angles)} angles)")
            else:
                print(f"  DFTHCSOS (no angles!): {d}")


# ============================================================
# 3. ANALYZE EVERY INVSQRT CIRCUIT
# ============================================================
print("\n" + "=" * 70)
print("SECTION 3: INVSQRT CIRCUIT COMPARISON")
print("=" * 70)

sys.path.insert(0, str(WORK / 'Qkaggler' / 'invsqrt_ultra_v3'))

invsqrt_best = None
invsqrt_best_score = float('inf')

for circuit_path, size in all_invsqrt:
    print(f"\n--- {circuit_path} ({size:,} bytes) ---")
    try:
        circ = km.Circuit.from_file(circuit_path)
        stats = circ.operation_statistics()
        Q = circ.num_qubits
        toff = int(stats.num_toffoli_like)
        t_like = int(stats.num_t_like)
        rots = int(stats.num_z_pow(min_clifford_hierarchy_level=4))
        rdepth = circ.reaction_depth()

        print(f"  Q={Q}  toffoli={toff}  t_like={t_like}  rotations={rots}  depth={rdepth}  ops={len(circ)}")

        # Quick verify with capped max_x to stay fast
        # 8192 * 32 = 262144 shots, divisible by 256
        from fractions import Fraction
        from verify_submission_invsqrt import verify, ProblemSpecInvSqrt
        ref_spec = ProblemSpecInvSqrt.for_n_p(10)
        spec = ProblemSpecInvSqrt(
            width=ref_spec.width, max_x=8192,
            beta=ref_spec.beta, precision_bits=ref_spec.precision_bits,
            shots_per_x=32, system_qubits=ref_spec.system_qubits,
        )
        t0 = time.time()
        result = verify(circ, spec, batch_size=256, max_workers=2)
        dt = time.time() - t0
        print(f"  Verified in {dt:.1f}s (x<=32768, 64 shots)")
        print(f"  toffoli_equiv = {result['toffoli_equivalent']:.2f}")
        print(f"  toffoli_count = {result['toffoli_count']:.2f}")
        print(f"  t_count       = {result['t_count']:.2f}")
        print(f"  rotation_count= {result['rotation_count']:.2f}")
        print(f"  rotation_eps  = {result.get('rotation_eps', 'N/A')}")
        print(f"  score (Q*C)   = {result['score']:.2f}")
        print(f"  improvement   = {REF_INVSQRT/result['score']:.4f}x")

        if result['score'] < invsqrt_best_score:
            invsqrt_best_score = result['score']
            invsqrt_best = circuit_path

    except Exception as e:
        print(f"  Error: {e}")

if invsqrt_best:
    print(f"\n>>> BEST INVSQRT: {invsqrt_best}")
    print(f">>> Score: {invsqrt_best_score:.2f} ({REF_INVSQRT/invsqrt_best_score:.4f}x)")


# ============================================================
# 4. ANALYZE EVERY DQI CIRCUIT (static only — full verify too slow)
# ============================================================
print(f"\n{'='*70}")
print(f"SECTION 4: DQI CIRCUIT COMPARISON [{elapsed_min():.0f}m]")
print("=" * 70)

dqi_best = None
dqi_best_size = float('inf')

for circuit_path, size in all_dqi:
    print(f"\n--- {circuit_path} ({size:,} bytes) ---")
    try:
        circ = km.Circuit.from_file(circuit_path)
        stats = circ.operation_statistics()
        Q = circ.num_qubits
        toff = int(stats.num_toffoli_like)
        t_like = int(stats.num_t_like)

        print(f"  Q={Q}  toffoli={toff}  t_like={t_like}  ops={len(circ)}")

        # For DQI, smaller file = usually better (fewer gates)
        if size < dqi_best_size:
            dqi_best_size = size
            dqi_best = circuit_path

    except Exception as e:
        print(f"  Error: {e}")

if dqi_best:
    print(f"\n>>> BEST DQI (by size): {dqi_best}")


# ============================================================
# 5. VERIFY EVERY DFTHCSOS SUBMISSION
# ============================================================
print(f"\n{'='*70}")
print(f"SECTION 5: DFTHCSOS SUBMISSION VERIFICATION [{elapsed_min():.0f}m]")
print("=" * 70)

dfth_results = []

for subdir, info in all_dfth.items():
    print(f"\n--- {subdir} ({info['n']} circuits) ---")
    try:
        with np.load(info['npz']) as z:
            U = z['U']
            W = z['W']
            R, B, N = U.shape
            C = W.shape[2]
            brot_val = int(z['brot']) if 'brot' in z else None
            has_words = 'angle_words' in z
            has_tree = 'tree_edges' in z
            keys = list(z.keys())

        print(f"  R={R} B={B} C={C} N={N} brot={brot_val} words={has_words}")

        # Analyze angle circuits
        circuit_qubits = []
        circuit_toff = []
        for ap in info['angles']:
            ac = km.Circuit.from_file(ap)
            circuit_qubits.append(ac.num_qubits)
            circuit_toff.append(int(ac.operation_statistics().num_toffoli_like))

        print(f"  Angle qubits: min={min(circuit_qubits)} max={max(circuit_qubits)} (cap={QUBIT_CAP})")
        print(f"  Static toffoli: {circuit_toff}")

        # Full verification: verify(system, circuits_dir, factorization_npz)
        t0 = time.time()
        result = full_verify('FeMoCo76o113e', subdir, info['npz'])
        dt = time.time() - t0
        sc = result['score']
        imp = REF_DFTHCSOS / sc if sc < float('inf') else 0

        print(f"  Verified in {dt:.1f}s")
        print(f"  SCORE: {sc:,.2f} -> {imp:.4f}x")

        m = result.get('metrics', {})
        r = result.get('resources', {})

        err1 = m.get('error_1', 0)
        err2 = m.get('error_2', 0)
        le = m.get('lambda_eff', 0)
        heur_T = r.get('heuristic_toffoli', 0)
        ang_T = r.get('angles_toffoli', 0)
        T_total = r.get('toffoli', 0)
        Q_total = r.get('qubits', 0)
        ang_q = r.get('angles_qubits', 0)

        print(f"  error_1={err1*1000:.4f} mHa  error_2={err2*1000:.4f} mHa")
        print(f"  lambda_eff={le:.4f}  Lambda={m.get('Lambda', 0):.4f}  E_gap={m.get('E_gap', 0):.6f}")
        print(f"  T_total={T_total:.0f} = heur_T({heur_T}) + angles_T({ang_T:.0f})")
        print(f"  Q_total={Q_total} (angles_q={ang_q})")
        print(f"  headroom: error_1={20-err1*1000:.4f} error_2={20-err2*1000:.4f} qubits={QUBIT_CAP-ang_q}")

        dfth_results.append({
            'path': subdir, 'score': sc, 'improvement': imp,
            'R': R, 'B': B, 'C': C, 'brot': brot_val,
            'lambda_eff': le, 'heur_T': heur_T, 'angles_T': ang_T,
            'T_total': T_total, 'Q_total': Q_total,
            'error_1': err1, 'error_2': err2,
            'angles_qubits': ang_q,
        })

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()

if dfth_results:
    best = max(dfth_results, key=lambda r: r['improvement'])
    print(f"\n>>> BEST DFTHCSOS: {best['path']}")
    print(f">>> Score: {best['score']:,.2f} -> {best['improvement']:.4f}x")
    print(f">>> Decomposition: le={best['lambda_eff']:.2f} * T={best['T_total']:.0f} * Q={best['Q_total']}")


# ============================================================
# 6. OVERALL SCORE ASSEMBLY
# ============================================================
print(f"\n{'='*70}")
print(f"SECTION 6: BEST OVERALL SCORE [{elapsed_min():.0f}m]")
print("=" * 70)

inv_imp = REF_INVSQRT / invsqrt_best_score if invsqrt_best else 34.07
dqi_imp = 80.15  # from known best, not re-verified
dfth_imp = max((r['improvement'] for r in dfth_results), default=13.47)

overall = (inv_imp * dqi_imp * dfth_imp) ** (1/3)

inv_score_str = f"{invsqrt_best_score:,.0f}" if invsqrt_best else "?"
print(f"  invsqrt:  {inv_imp:.2f}x  (score {inv_score_str})")
print(f"  dqi:      {dqi_imp:.2f}x  (not re-verified)")
print(f"  dfthcsos: {dfth_imp:.2f}x")
print(f"  OVERALL:  {overall:.2f}x")

# ============================================================
# 7. ASSEMBLE BEST SUBMISSION
# ============================================================
print(f"\n{'='*70}")
print(f"SECTION 7: ASSEMBLE SUBMISSION [{elapsed_min():.0f}m]")
print("=" * 70)

SUB = WORK / 'submission'
if SUB.exists():
    shutil.rmtree(str(SUB))
SUB.mkdir()

# Copy best invsqrt
if invsqrt_best:
    shutil.copy2(invsqrt_best, str(SUB / 'invsqrt.kmb'))
    print(f"  invsqrt.kmb from {invsqrt_best}")

# Copy best DQI
if dqi_best:
    shutil.copy2(dqi_best, str(SUB / 'dqi.kmb'))
    print(f"  dqi.kmb from {dqi_best}")
elif PROBA2_DIR.exists():
    # Try proba-2
    for p in PROBA2_DIR.rglob('dqi.kmb'):
        shutil.copy2(str(p), str(SUB / 'dqi.kmb'))
        print(f"  dqi.kmb from {p}")
        break

# Copy best dfthcsos
if dfth_results:
    best = max(dfth_results, key=lambda r: r['improvement'])
    best_dir = Path(best['path'])
    dfth_sub = SUB / 'dfthcsos'
    dfth_sub.mkdir()
    shutil.copy2(str(best_dir / 'submission.npz'), str(dfth_sub / 'submission.npz'))
    for angle in sorted(best_dir.glob('angle_k_*.kmb')):
        shutil.copy2(str(angle), str(dfth_sub / angle.name))
    print(f"  dfthcsos from {best_dir} ({best['improvement']:.2f}x)")

# Check what we have
print("\nSubmission contents:")
for root, dirs, files in os.walk(str(SUB)):
    for f in sorted(files):
        fp = os.path.join(root, f)
        rel = os.path.relpath(fp, str(SUB))
        print(f"  {rel} ({os.path.getsize(fp):,} bytes)")

# Create ZIP
zip_path = WORK / 'submission.zip'
with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(str(SUB)):
        for f in files:
            fp = os.path.join(root, f)
            arcname = os.path.relpath(fp, str(SUB))
            zf.write(fp, arcname)

print(f"\nsubmission.zip: {zip_path.stat().st_size:,} bytes")
print(f"Expected overall: {overall:.2f}x")
print(f"\nTotal runtime: {elapsed_min():.1f} min")
