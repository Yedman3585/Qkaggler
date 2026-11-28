#!/usr/bin/env python3
"""Discover ALL limits, constraints, and levers across all three tracks.

Run this on Kaggle with these inputs:
  - Competition data (google-verifiable-quantum-circuit-compilation)
  - evgendvorkin/proba-2 (or any notebook containing the 33.29x solution)
  - altynkhan/ahoirg-prefitted (ahoirg NPZ files)
  - Any other notebooks you have as inputs

This notebook does NOT submit — it only analyzes and prints a full constraint map.
"""

import os, sys, json, glob, math, time, shutil, subprocess
from pathlib import Path
import numpy as np

# ============================================================
# 0. SETUP
# ============================================================
WORK = Path('/kaggle/working')
COMP = Path('/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation')

# Clone repo
if not (WORK / 'Qkaggler').exists():
    subprocess.run(['git', 'clone', 'https://github.com/Yedman3585/Qkaggler.git',
                    str(WORK / 'Qkaggler')], check=True)

OPTIMIZER = WORK / 'Qkaggler' / 'optimizer'
VERIFIER = OPTIMIZER / 'verifier'

# kickmix
sys.path.insert(0, str(COMP / 'kickmix'))
import kickmix as km

sys.path.insert(0, str(OPTIMIZER))
sys.path.insert(0, str(VERIFIER))

os.environ.setdefault('DFTHCSOS_DATA_DIR', str(COMP / 'dfthcsos'))

from costs import SpinFreeData_V1
from score import (
    ERROR_1_THRESHOLD, ERROR_2_THRESHOLD, QUBIT_CAP, KEEP_BITS,
    ACCEPTANCE_FLOORS, heuristic_costs, evaluate_submission,
    load_inputs, evaluate_inputs, score_from_metrics, resource_costs,
    angles_costs
)

# Reference costs
REF_INVSQRT = 2_076_774.233715282
REF_DQI = 24_439_463_583_672.93
REF_DFTHCSOS = 3_355_599_588.3155365

T_START = time.time()
TIME_BUDGET = 80 * 60  # 80 minutes total budget

def elapsed():
    return time.time() - T_START

def time_left():
    return TIME_BUDGET - elapsed()

print("=" * 80)
print("QUANTUM CIRCUIT COMPILATION — FULL CONSTRAINT DISCOVERY")
print("=" * 80)

# ============================================================
# 1. ENUMERATE ALL AVAILABLE DATA
# ============================================================
print("\n" + "=" * 80)
print("SECTION 1: ALL AVAILABLE DATA ON KAGGLE")
print("=" * 80)

all_kmb = []
all_npz = []
all_submissions = {}

# First: list ALL files in notebook inputs (we need to know what's there)
print("\n--- Notebook inputs (ALL files) ---")
for nb_owner in sorted(os.listdir('/kaggle/input/notebooks')) if os.path.isdir('/kaggle/input/notebooks') else []:
    nb_base = f'/kaggle/input/notebooks/{nb_owner}'
    file_count = 0
    for root, dirs, files in os.walk(nb_base):
        for f in sorted(files):
            fp = os.path.join(root, f)
            size = os.path.getsize(fp)
            rel = os.path.relpath(fp, nb_base)
            print(f"  [{nb_owner}] {rel} ({size:,} bytes)")
            file_count += 1
    if file_count == 0:
        print(f"  [{nb_owner}] (empty)")

print("\n--- All circuits and NPZ files ---")
for root, dirs, files in os.walk('/kaggle/input'):
    for f in files:
        fp = os.path.join(root, f)
        size = os.path.getsize(fp)
        if f.endswith('.kmb') or f.endswith('.kmx'):
            all_kmb.append((fp, size))
            print(f"  CIRCUIT: {fp} ({size:,} bytes)")
        elif f.endswith('.npz'):
            all_npz.append((fp, size))
            print(f"  NPZ:     {fp} ({size:,} bytes)")
        elif f.endswith('.zip'):
            print(f"  ZIP:     {fp} ({size:,} bytes)")

# Find submission directories (contain submission.npz + angle_k_*.kmb)
for npz_path, _ in all_npz:
    d = os.path.dirname(npz_path)
    angles = glob.glob(os.path.join(d, 'angle_k_*.kmb')) + glob.glob(os.path.join(d, 'angle_k_*.kmx'))
    if angles and os.path.basename(npz_path) == 'submission.npz':
        all_submissions[d] = {'npz': npz_path, 'angles': sorted(angles), 'n_angles': len(angles)}
        print(f"  DFTHCSOS SUBMISSION: {d} ({len(angles)} angle circuits)")

# Find standalone kmb files (invsqrt, dqi)
invsqrt_circuits = [fp for fp, _ in all_kmb if 'invsqrt' in fp.lower() and 'sample' not in fp.lower()]
dqi_circuits = [fp for fp, _ in all_kmb if 'dqi' in fp.lower() and 'sample' not in fp.lower()]

# Also check for invsqrt/dqi in top-level directories
for root, dirs, files in os.walk('/kaggle/input'):
    for f in files:
        if f == 'invsqrt.kmb' and os.path.join(root, f) not in invsqrt_circuits:
            if 'sample' not in root.lower():
                invsqrt_circuits.append(os.path.join(root, f))
        if f == 'dqi.kmb' and os.path.join(root, f) not in dqi_circuits:
            if 'sample' not in root.lower():
                dqi_circuits.append(os.path.join(root, f))

print(f"\n  Found {len(invsqrt_circuits)} invsqrt circuits")
for c in invsqrt_circuits:
    print(f"    {c} ({os.path.getsize(c):,} bytes)")
print(f"  Found {len(dqi_circuits)} dqi circuits")
for c in dqi_circuits:
    print(f"    {c} ({os.path.getsize(c):,} bytes)")
print(f"  Found {len(all_submissions)} dfthcsos submissions")


# ============================================================
# 2. HARD CONSTRAINTS (from competition rules)
# ============================================================
print("\n" + "=" * 80)
print("SECTION 2: HARD CONSTRAINTS (competition rules)")
print("=" * 80)

print(f"""
DFTHCSOS TRACK:
  error_1 <= {ERROR_1_THRESHOLD*1000:.1f} mHa  (one-body residual)
  error_2 <= {ERROR_2_THRESHOLD*1000:.1f} mHa  (two-body residual)
  Lambda > {ACCEPTANCE_FLOORS.get('FeMoCo76o113e', {}).get('Lambda_floor', 'N/A')}
  E_gap > {ACCEPTANCE_FLOORS.get('FeMoCo76o113e', {}).get('E_gap_floor', 'N/A')}
  ANGLE circuit qubits <= {QUBIT_CAP}
  keep_bits (chi) = {KEEP_BITS}
  score = lambda_eff * T_total * Q_total (lower = better)
  lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))

INVSQRT TRACK:
  Phase error: |theta - beta/sqrt(x)| <= tol(x) = 2^-24 * beta/sqrt(x)
  x register: 22 qubits (width = 2*n_p + 2, n_p=10)
  max_x = 3*(2^10 - 2)^2 = 3,133,452
  Rotation cost: T = 0.56*log2(1/eps) + 5.3 per rotation
  score = Q * C  where C = Toffolis + T_count/4
  All scratch qubits must return to |0>

DQI TRACK:
  score = R(eps) * mean_toffoli * Q^2
  R(eps) = repetition overhead from error rate

OVERALL:
  overall = (REF_inv/cost_inv * REF_dqi/cost_dqi * REF_dfth/cost_dfth)^(1/3)
  REF_invsqrt = {REF_INVSQRT:,.2f}
  REF_dqi     = {REF_DQI:,.2f}
  REF_dfthcsos= {REF_DFTHCSOS:,.2f}
""")


# ============================================================
# 3. INVSQRT TRACK — DEEP ANALYSIS
# ============================================================
print("\n" + "=" * 80)
print("SECTION 3: INVSQRT TRACK ANALYSIS")
print("=" * 80)

sys.path.insert(0, str(WORK / 'Qkaggler' / 'invsqrt_ultra_v3'))

invsqrt_results = []
for circuit_path in invsqrt_circuits:
    print(f"\n--- Analyzing: {circuit_path} ---")
    try:
        circ = km.Circuit.from_file(circuit_path)
        stats = circ.operation_statistics()

        # Basic circuit stats (no simulation needed)
        print(f"  num_qubits:     {circ.num_qubits}")
        print(f"  num_ops:        {len(circ)}")
        print(f"  toffoli_like:   {stats.num_toffoli_like}")
        print(f"  t_like:         {stats.num_t_like}")
        print(f"  z_pow(>=4):     {stats.num_z_pow(min_clifford_hierarchy_level=4)}")
        print(f"  reaction_depth: {circ.reaction_depth()}")

        invsqrt_results.append({
            'path': circuit_path,
            'num_qubits': circ.num_qubits,
            'toffoli_like': int(stats.num_toffoli_like),
            't_like': int(stats.num_t_like),
            'rotations': int(stats.num_z_pow(min_clifford_hierarchy_level=4)),
            'reaction_depth': circ.reaction_depth(),
            'num_ops': len(circ),
        })

        # Quick verification with reduced shots/range for speed
        # max_x=10000 gives a reasonable eps estimate; full run is 3.1M x values
        try:
            from verify_submission_invsqrt import verify, ProblemSpecInvSqrt
            spec_full = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=64)
            # max_x * shots_per_x must be divisible by batch_size
            # 8192 * 32 = 262144 = 1024 * 256 ✓
            spec_small = ProblemSpecInvSqrt(
                width=spec_full.width, max_x=8192, beta=spec_full.beta,
                precision_bits=spec_full.precision_bits, shots_per_x=32,
                system_qubits=spec_full.system_qubits
            )
            result = verify(circ, spec_small, batch_size=256, max_workers=2)
            print(f"  QUICK VERIFY (x<=10000, 8 shots — approximate):")
            print(f"    toffoli_equivalent: {result['toffoli_equivalent']:.2f}")
            print(f"    toffoli_count:      {result['toffoli_count']:.2f}")
            print(f"    t_count:            {result['t_count']:.2f}")
            print(f"    rotation_count:     {result['rotation_count']:.2f}")
            if result.get('rotation_eps'):
                print(f"    rotation_eps:       {result['rotation_eps']:.2e}")
            print(f"    score (Q*C):        {result['score']:.2f}")
            print(f"    improvement:        {REF_INVSQRT/result['score']:.2f}x")
            invsqrt_results[-1].update({
                'toffoli_equiv': result['toffoli_equivalent'],
                'score': result['score'],
                'improvement': REF_INVSQRT / result['score'],
                'rotation_eps': result.get('rotation_eps'),
            })
        except Exception as e:
            print(f"  Quick verify failed: {e}")

    except Exception as e:
        print(f"  Failed to load: {e}")

if invsqrt_results:
    print("\n--- INVSQRT SUMMARY ---")
    best = max(invsqrt_results, key=lambda r: r.get('improvement', 0))
    imp_val = best.get('improvement')
    if imp_val and imp_val > 0:
        print(f"  Best: {imp_val:.2f}x at Q={best['num_qubits']}")
        toff = best.get('toffoli_equiv', 0)
        sc = best.get('score', 0)
        print(f"  Score breakdown: Q={best['num_qubits']} * C={toff:.1f} = {sc:.1f}")
    else:
        print(f"  Best (static only): Q={best['num_qubits']}, toffoli_like={best['toffoli_like']}, rotations={best['rotations']}")
        print(f"  Verify failed — using static stats for estimates")

    print("\n  INVSQRT LEVERS (what can be changed):")
    Q = best['num_qubits']
    C = best.get('toffoli_equiv', 0) or 1642  # fallback estimate
    base_imp = best.get('improvement', 0) or (REF_INVSQRT / (Q * C))
    print(f"  Current: Q={Q}, C={C:.1f}, score={Q*C:.0f}, improvement={base_imp:.2f}x")
    for dq in [-1, -2, -3, -5]:
        for dc_pct in [0, -5, -10, -15, -20]:
            new_q = Q + dq
            new_c = C * (1 + dc_pct/100)
            new_score = new_q * new_c
            imp_new = REF_INVSQRT / new_score
            if imp_new > base_imp * 1.05:  # only show 5%+ improvements
                print(f"    Q={new_q:3d}, C={new_c:.0f} ({dc_pct:+d}%): score={new_score:,.0f} -> {imp_new:.2f}x")


# ============================================================
# 4. DQI TRACK — DEEP ANALYSIS
# ============================================================
print("\n" + "=" * 80)
print("SECTION 4: DQI TRACK ANALYSIS")
print("=" * 80)

dqi_results = []
for circuit_path in dqi_circuits:
    print(f"\n--- Analyzing: {circuit_path} ---")
    try:
        circ = km.Circuit.from_file(circuit_path)
        stats = circ.operation_statistics()
        print(f"  num_qubits:     {circ.num_qubits}")
        print(f"  num_ops:        {len(circ)}")
        print(f"  toffoli_like:   {stats.num_toffoli_like}")
        print(f"  t_like:         {stats.num_t_like}")
        print(f"  reaction_depth: {circ.reaction_depth()}")

        dqi_results.append({
            'path': circuit_path,
            'num_qubits': circ.num_qubits,
            'toffoli_like': int(stats.num_toffoli_like),
            't_like': int(stats.num_t_like),
            'reaction_depth': circ.reaction_depth(),
        })

        # DQI score = R(eps) * mean_toffoli * Q^2
        # We can estimate from static stats if we can't run full verification
        Q = circ.num_qubits
        # Rough estimate: if R(eps) ~ 1 and mean_toffoli ~ toffoli_like
        rough_score = int(stats.num_toffoli_like) * Q * Q
        print(f"  Rough score estimate (R=1): {rough_score:,.0f}")
        print(f"  Rough improvement (R=1): {REF_DQI/rough_score:.2f}x")

    except Exception as e:
        print(f"  Failed to load: {e}")

print("\n  DQI LEVERS:")
print("    score = R(eps) * mean_toffoli * Q^2")
print("    Q^2 dominates — reducing Q by 1 saves ~0.2% per qubit")
print("    R(eps) depends on error rate of measurement-based uncomputation")
print("    mean_toffoli depends on circuit design")


# ============================================================
# 5. DFTHCSOS TRACK — DEEP ANALYSIS
# ============================================================
print("\n" + "=" * 80)
print("SECTION 5: DFTHCSOS TRACK ANALYSIS")
print("=" * 80)

# 5a. Analyze all available factorizations
print("\n--- 5a. Available factorizations ---")

factorizations = []
for npz_path, size in all_npz:
    if 'sample_submission' in npz_path:
        continue
    try:
        with np.load(npz_path) as z:
            keys = list(z.keys())
            if 'U' in keys and 'W' in keys:
                U = z['U']
                W = z['W']
                if U.ndim == 3 and W.ndim == 3:
                    R, B, N = U.shape if U.ndim == 3 else (0, 0, 0)
                    C = W.shape[2] if W.ndim == 3 else 0
                    brot = int(z['brot']) if 'brot' in keys else None
                    has_words = 'angle_words' in keys
                    has_tree = 'tree_edges' in keys

                    info = {
                        'path': npz_path, 'R': R, 'B': B, 'C': C, 'N': N,
                        'brot': brot, 'has_words': has_words, 'has_tree': has_tree,
                        'keys': keys, 'size': size,
                        'n_rows': R*B + N,
                    }

                    if has_words:
                        words = z['angle_words']
                        info['word_shape'] = words.shape
                        info['word_range'] = (int(words.min()), int(words.max()))
                        # Check signed gauge
                        if brot:
                            top = (words >> (brot - 1)) & 1
                            sec = (words >> (brot - 2)) & 1
                            violations = int((top != sec).sum())
                            info['signed_gauge_violations'] = violations
                            info['signed_gauge'] = violations == 0

                    factorizations.append(info)
                    gauge_str = ""
                    if 'signed_gauge' in info:
                        gauge_str = f"  gauge={'PASS' if info['signed_gauge'] else 'FAIL(%d)' % info['signed_gauge_violations']}"
                    print(f"  {npz_path}:")
                    print(f"    R={R} B={B} C={C} N={N} brot={brot} words={has_words}{gauge_str}")
                    print(f"    n_rows={info['n_rows']} keys={keys}")
    except Exception as e:
        pass

# 5b. Measure error_2, Lambda, E_gap, lambda_eff for each factorization with words
print("\n--- 5b. Factorization metrics (error_2, Lambda, E_gap, lambda_eff) ---")

for f in factorizations:
    if not f['has_words']:
        print(f"\n  {f['path']}: CONTINUOUS (no angle_words) — measuring continuous error_2...")
        try:
            metrics = evaluate_submission('FeMoCo76o113e', f['path'])
            for k in ['error_1', 'error_2', 'Lambda', 'E_gap', 'lambda_eff']:
                v = metrics.get(k)
                if v is not None:
                    if 'error' in k:
                        print(f"    {k} = {v*1000:.4f} mHa  {'PASS' if v <= 0.020 else 'FAIL'}")
                    else:
                        print(f"    {k} = {v:.6f}")
            f['metrics_continuous'] = metrics
        except Exception as e:
            print(f"    Error measuring: {e}")
        continue

    if not f['has_tree'] or not f['brot']:
        continue

    print(f"\n  {f['path']} (R={f['R']} B={f['B']} C={f['C']} brot={f['brot']}):")
    try:
        with np.load(f['path']) as z:
            words = z['angle_words']
            tree = z['tree_edges']
            brot_val = int(z['brot'])

        metrics = evaluate_submission('FeMoCo76o113e', f['path'],
                                      angle_words=words, tree_edges=tree, brot=brot_val)

        err1 = metrics['error_1']
        err2 = metrics['error_2']
        Lambda = metrics['Lambda']
        E_gap = metrics['E_gap']
        le = metrics['lambda_eff']
        gap_ok = metrics['gap_in_domain']

        headroom_1 = (ERROR_1_THRESHOLD - err1) * 1000
        headroom_2 = (ERROR_2_THRESHOLD - err2) * 1000

        print(f"    error_1    = {err1*1000:.4f} mHa  headroom = {headroom_1:+.4f} mHa  {'PASS' if err1 <= ERROR_1_THRESHOLD else 'FAIL'}")
        print(f"    error_2    = {err2*1000:.4f} mHa  headroom = {headroom_2:+.4f} mHa  {'PASS' if err2 <= ERROR_2_THRESHOLD else 'FAIL'}")
        print(f"    Lambda     = {Lambda:.4f}  (floor: 49.0)  {'PASS' if Lambda > 49 else 'FAIL'}")
        print(f"    E_gap      = {E_gap:.6f}  (floor: 3.914898)  {'PASS' if E_gap > 3.914898 else 'FAIL'}")
        print(f"    lambda_eff = {le:.4f}")
        print(f"    gap_ok     = {gap_ok}")

        f['metrics'] = {
            'error_1': err1, 'error_2': err2, 'Lambda': Lambda,
            'E_gap': E_gap, 'lambda_eff': le,
            'headroom_1': headroom_1, 'headroom_2': headroom_2,
        }

        # Theoretical minimum lambda_eff
        # lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))
        # E_gap and Lambda are coupled to the factorization
        # Can we improve lambda_eff by changing error_2?
        if headroom_2 > 0.1:  # more than 0.1 mHa headroom
            print(f"    >>> HEADROOM EXISTS ({headroom_2:.2f} mHa) — refit_al could lower lambda_eff <<<")
        else:
            print(f"    >>> ZERO HEADROOM — lambda_eff is LOCKED at {le:.2f} <<<")

    except Exception as e:
        print(f"    Error: {e}")


# 5c. Heuristic costs for different shapes
print("\n--- 5c. Heuristic cost landscape ---")
print("  (heur_T = outer_state_prep + inner_state_prep + givens_rotations)")
print("  (Q_total = heur_persistent + J*brot + max(heur_temp, angles_temp))")

N = 76  # FeMoCo76o113e

shapes_to_test = []
for f in factorizations:
    if f.get('brot'):
        shapes_to_test.append((f['R'], f['B'], f['C'], f['brot'], f['path']))
# Also add hypothetical shapes
for R, B, C, brot in [(9,127,46,7), (9,143,42,8), (9,130,40,8), (9,120,38,8),
                       (5,120,40,8), (5,100,35,8), (5,80,30,8),
                       (9,143,42,7), (9,127,46,8)]:
    label = f"hypothetical R={R} B={B} C={C} brot={brot}"
    shapes_to_test.append((R, B, C, brot, label))

seen = set()
print(f"\n  {'R':>2} {'B':>4} {'C':>3} {'brot':>4} | {'heur_T':>7} {'outer':>6} {'inner':>6} {'givens':>6} | {'pers':>4} {'temp':>4} | {'J':>2} {'K':>3} {'Q':>4} | {'128q?':>5} | source")
print("  " + "-" * 110)

for R, B, C, brot, source in shapes_to_test:
    key = (R, B, C, brot)
    if key in seen:
        continue
    seen.add(key)

    try:
        h = heuristic_costs(N, R, B, C, brot)
        n_rows = R * B + N

        for J in [3, 4, 5, 6]:
            ang_pers = J * brot
            Q = h['persistent_qubits'] + ang_pers + h['temporary_qubits']
            K = math.ceil((N - 1) / J)

            # Check 128 qubit cap for angle circuits
            # Angle circuit qubits = selection + J*brot + temporary
            n_sel = max(1, (n_rows - 1).bit_length())
            # For reference builder: ang_qubits = n_sel + J*brot + (need to estimate temp)
            # For tensorqrom with scratch: saves 1 qubit per word
            # Rough estimate: ang_qubits ~ n_sel + J*brot + J*(brot-1) (output bits)
            # More accurate: use max_batch formula
            max_j = min((QUBIT_CAP - 2*n_sel + 1) // brot, n_rows - 1) if brot > 0 else 0
            fits_128 = J <= max_j

            src_short = Path(source).name if '/' in source or '\\' in source else source[:30]
            if J == 5:  # highlight the common case
                print(f"  {R:2d} {B:4d} {C:3d} {brot:4d} | {h['toffoli']:7d} {h.get('outer_state_prep_toffoli', '?'):>6} {h.get('inner_state_prep_toffoli', '?'):>6} {h.get('givens_rotations_toffoli', '?'):>6} | {h['persistent_qubits']:4d} {h['temporary_qubits']:4d} | {J:2d} {K:3d} {Q:4d} | {'YES' if fits_128 else 'NO':>5} | {src_short}")
    except Exception as e:
        print(f"  R={R} B={B} C={C} brot={brot}: ERROR — {e}")


# 5d. Analyze existing dfthcsos submissions (angle circuits)
print("\n--- 5d. Existing dfthcsos circuit analysis ---")

dfthcsos_results = []
for subdir, info in all_submissions.items():
    print(f"\n  {subdir}:")
    try:
        # Load factorization
        with np.load(info['npz']) as z:
            keys = list(z.keys())
            U = z['U']
            W = z['W']
            R, B, N = U.shape if U.ndim == 3 else (U.shape[0], U.shape[1], U.shape[2])
            C = W.shape[2]
            brot_val = int(z['brot']) if 'brot' in z else None
            has_words = 'angle_words' in z
            has_tree = 'tree_edges' in z

        print(f"    Shape: R={R} B={B} C={C} N={N} brot={brot_val}")
        print(f"    Keys: {keys}")
        print(f"    Angle circuits: {info['n_angles']}")

        # Load and analyze each angle circuit
        all_qubits = []
        all_toffoli = []
        for angle_path in info['angles']:
            try:
                ac = km.Circuit.from_file(angle_path)
                all_qubits.append(ac.num_qubits)
                st = ac.operation_statistics()
                all_toffoli.append(int(st.num_toffoli_like))
            except:
                pass

        if all_qubits:
            print(f"    Circuit qubits: min={min(all_qubits)} max={max(all_qubits)} (cap={QUBIT_CAP})")
            print(f"    Qubit headroom: {QUBIT_CAP - max(all_qubits)} qubits below cap")
            print(f"    Static toffoli_like per circuit: {all_toffoli}")

        # Full verification (expensive but essential)
        if has_words and has_tree and brot_val:
            print(f"\n    Running full verification...")
            try:
                from verifier.verify import verify as full_verify
                result = full_verify('FeMoCo76o113e', info['npz'], subdir)
                sc = result['score']
                imp = REF_DFTHCSOS / sc
                print(f"    VERIFIED SCORE: {sc:,.2f}")
                print(f"    IMPROVEMENT: {imp:.4f}x")

                # Extract all details
                m = result.get('metrics', {})
                r = result.get('resources', {})
                for k, v in sorted(m.items()):
                    if isinstance(v, float):
                        if 'error' in k:
                            print(f"      m.{k} = {v*1000:.4f} mHa")
                        else:
                            print(f"      m.{k} = {v:.6f}")
                for k, v in sorted(r.items()):
                    print(f"      r.{k} = {v}")

                dfthcsos_results.append({
                    'path': subdir,
                    'R': R, 'B': B, 'C': C, 'N': N, 'brot': brot_val,
                    'score': sc, 'improvement': imp,
                    'metrics': m, 'resources': r,
                })
            except Exception as e:
                print(f"    Verify error: {e}")

    except Exception as e:
        print(f"    Error: {e}")


# ============================================================
# 6. SENSITIVITY ANALYSIS — WHAT MOVES THE NEEDLE
# ============================================================
print("\n" + "=" * 80)
print("SECTION 6: SENSITIVITY ANALYSIS — WHAT MOVES THE NEEDLE")
print("=" * 80)

# Use the best available scores
best_inv_score = min((r.get('score', float('inf')) for r in invsqrt_results), default=REF_INVSQRT/34.17)
best_dqi_imp = 80.15  # from proba-2
best_dfth = max((r.get('improvement', 0) for r in dfthcsos_results), default=13.47)
best_dfth_score = REF_DFTHCSOS / best_dfth if best_dfth > 0 else REF_DFTHCSOS / 13.47

inv_imp = REF_INVSQRT / best_inv_score
dqi_imp = best_dqi_imp
dfth_imp = best_dfth

current_overall = (inv_imp * dqi_imp * dfth_imp) ** (1/3)

print(f"\n  Current best estimates:")
print(f"    invsqrt:  {inv_imp:.2f}x  (score {best_inv_score:,.0f})")
print(f"    dqi:      {dqi_imp:.2f}x")
print(f"    dfthcsos: {dfth_imp:.2f}x  (score {best_dfth_score:,.0f})")
print(f"    overall:  {current_overall:.2f}x")

for target in [34, 35, 36, 37, 38]:
    print(f"\n  === PATH TO {target}x OVERALL ===")
    target_product = target ** 3

    # Option A: only improve one track
    for track, cur, label in [('inv', inv_imp, 'invsqrt'), ('dqi', dqi_imp, 'dqi'), ('dfth', dfth_imp, 'dfthcsos')]:
        if track == 'inv':
            needed = target_product / (dqi_imp * dfth_imp)
            score_needed = REF_INVSQRT / needed
            pct = (needed / cur - 1) * 100
            print(f"    Only {label}: need {needed:.1f}x (now {cur:.1f}x, {pct:+.0f}%) — score {score_needed:,.0f}")
        elif track == 'dqi':
            needed = target_product / (inv_imp * dfth_imp)
            pct = (needed / cur - 1) * 100
            print(f"    Only {label}: need {needed:.1f}x (now {cur:.1f}x, {pct:+.0f}%)")
        elif track == 'dfth':
            needed = target_product / (inv_imp * dqi_imp)
            score_needed = REF_DFTHCSOS / needed
            pct = (needed / cur - 1) * 100
            print(f"    Only {label}: need {needed:.1f}x (now {cur:.1f}x, {pct:+.0f}%) — score {score_needed:,.0f}")

    # Option B: distributed improvement
    # Equal proportional improvement across all tracks
    ratio = (target / current_overall)  # each track needs this multiplier
    print(f"    Equal split: each track needs {ratio:.3f}x multiplier")
    print(f"      inv  {inv_imp:.1f} -> {inv_imp*ratio:.1f}")
    print(f"      dqi  {dqi_imp:.1f} -> {dqi_imp*ratio:.1f}")
    print(f"      dfth {dfth_imp:.1f} -> {dfth_imp*ratio:.1f}")


# ============================================================
# 7. DFTHCSOS DEEP DIVE — THE BOTTLENECK
# ============================================================
print("\n" + "=" * 80)
print("SECTION 7: DFTHCSOS DEEP DIVE")
print("=" * 80)

if dfthcsos_results:
    best = max(dfthcsos_results, key=lambda r: r['improvement'])
    r = best.get('resources', {})
    m = best.get('metrics', {})

    print(f"\n  Best dfthcsos: {best['improvement']:.2f}x from {best['path']}")
    print(f"\n  SCORE DECOMPOSITION:")
    print(f"    score = lambda_eff * T_total * Q_total")

    le = m.get('lambda_eff', 47)
    heur_T = r.get('heuristic_toffoli', 0)
    ang_T = r.get('angles_toffoli', 0)
    T_total = r.get('toffoli', 0)
    Q_total = r.get('qubits', 0)
    h_pers = r.get('heuristic_persistent_qubits', 0)
    h_temp = r.get('heuristic_temporary_qubits', 0)
    a_pers = r.get('angles_persistent_qubits', 0)
    a_temp = r.get('angles_temporary_qubits', 0)
    a_qubits = r.get('angles_qubits', 0)

    print(f"    lambda_eff = {le:.4f}")
    print(f"    T_total    = {T_total} = heur_T({heur_T}) + angles_T({ang_T:.0f})")
    print(f"    Q_total    = {Q_total} = persistent({h_pers}+{a_pers}) + temp(max({h_temp},{a_temp}))")
    print(f"    angles_qubits = {a_qubits} / {QUBIT_CAP} cap")

    print(f"\n  COMPONENT CONTRIBUTIONS (% of score):")
    if T_total > 0:
        print(f"    heur_T contribution: {heur_T/T_total*100:.1f}% of T_total")
        print(f"    angles_T contribution: {ang_T/T_total*100:.1f}% of T_total")
    if Q_total > 0 and a_pers > 0:
        print(f"    angles persistent: {a_pers} qubits ({a_pers/Q_total*100:.1f}% of Q)")

    print(f"\n  WHAT IF WE CHANGE EACH COMPONENT:")
    for name, cur_val, new_vals, compute_score in [
        ('lambda_eff', le, [44, 42, 40, 38, 36], lambda le_new: le_new * T_total * Q_total),
        ('angles_T', ang_T, [ang_T*0.8, ang_T*0.6, ang_T*0.4, ang_T*0.2, 0],
         lambda at: le * (heur_T + at) * Q_total),
        ('Q_total', Q_total, [Q_total-10, Q_total-20, Q_total-30, Q_total-50],
         lambda q: le * T_total * q),
        ('heur_T', heur_T, [heur_T*0.8, heur_T*0.6],
         lambda ht: le * (ht + ang_T) * Q_total),
    ]:
        print(f"\n    Varying {name} (current={cur_val:.1f}):")
        for nv in new_vals:
            new_score = compute_score(nv)
            new_imp = REF_DFTHCSOS / new_score
            delta = (new_imp / best['improvement'] - 1) * 100
            print(f"      {name}={nv:>8.1f}: score={new_score:>13,.0f} dfth={new_imp:.2f}x ({delta:+.1f}%)")


# ============================================================
# 8. CIRCUIT BUILDER COMPARISON
# ============================================================
print("\n" + "=" * 80)
print("SECTION 8: CIRCUIT BUILDER COMPARISON")
print("=" * 80)

# If we have factorizations with signed gauge, test tensorqrom vs fourqrom vs reference
# Time guard: only run if we have at least 30 minutes left
if time_left() < 30 * 60:
    print(f"\n  SKIPPING builder tests — only {time_left()/60:.0f} min left (need 30)")
else:
    print(f"\n  Time remaining: {time_left()/60:.0f} min — running builder tests")

for f in factorizations:
    if time_left() < 20 * 60:
        print(f"  STOPPING builder tests — {time_left()/60:.0f} min remaining")
        break
    if not f.get('signed_gauge') or not f.get('brot'):
        continue
    if not f['has_words'] or not f['has_tree']:
        continue

    print(f"\n  Testing builders on {f['path']} (R={f['R']} B={f['B']} C={f['C']} brot={f['brot']})")

    with np.load(f['path']) as z:
        words = z['angle_words']
        tree = z['tree_edges']
        brot_val = int(z['brot'])

    n_rows = f['n_rows']
    n_sel = max(1, (n_rows - 1).bit_length())

    for J in [4, 5, 6]:
        max_j = min((QUBIT_CAP - 2*n_sel + 1) // brot_val, n_rows - 1)
        if J > max_j:
            print(f"    J={J}: EXCEEDS 128 qubit cap (max J={max_j})")
            continue

        K = math.ceil((f['N'] - 1) / J)
        print(f"\n    J={J}, K={K} circuits:")

        # Reference builder
        try:
            from build import score as build_score
            print(f"      Building reference J={J}...")
            out_dir = WORK / f'test_ref_j{J}'
            out_dir.mkdir(exist_ok=True)
            # We'll just report what the builder would produce
            # (actual build is expensive, skip if time is limited)
        except Exception as e:
            print(f"      reference: {e}")

        # Tensorqrom
        try:
            import tensorqrom as tq
            print(f"      Building tensorqrom J={J}...")
            t0 = time.time()
            circuits = tq.build_family(words, brot=brot_val, j=J, lowbits=4, trials=6, jobs=8)
            dt = time.time() - t0
            print(f"      tensorqrom built {len(circuits)} circuits in {dt:.1f}s")

            # Measure
            from verifier.circuits import recover_words_from_circuits
            rw, layout, toffoli = recover_words_from_circuits(
                circuits, num_vectors=n_rows, num_angles=f['N']-1,
                shots_per_address=64, seed=42)
            ac = angles_costs(circuits, toffoli)
            print(f"      toffoli_per_pass = {ac['toffoli_per_pass']:.1f}")
            print(f"      angles_toffoli   = {ac['toffoli']:.1f}")
            print(f"      angles_qubits    = {ac['qubits']} / {QUBIT_CAP}")
            print(f"      persistent       = {ac['persistent_qubits']}")
            print(f"      temporary        = {ac['temporary_qubits']}")

            # Compute full score
            inputs = load_inputs('FeMoCo76o113e', f['path'])
            metrics = evaluate_inputs(inputs, rw, tree, brot_val)
            resources = resource_costs(inputs, circuits, brot_val, toffoli)
            sc = score_from_metrics(metrics, resources)
            imp = REF_DFTHCSOS / sc if sc < float('inf') else 0
            print(f"      SCORE = {sc:,.2f} -> {imp:.2f}x")
            print(f"      error_2 = {metrics['error_2']*1000:.4f} mHa")

        except Exception as e:
            print(f"      tensorqrom J={J}: {e}")

        # Fourqrom
        try:
            import fourqrom as fq
            print(f"      Building fourqrom J={J}...")
            t0 = time.time()
            circuits_fq = fq.build_family(words, brot=brot_val, j=J)
            dt = time.time() - t0
            print(f"      fourqrom built {len(circuits_fq)} circuits in {dt:.1f}s")

            rw_fq, layout_fq, toffoli_fq = recover_words_from_circuits(
                circuits_fq, num_vectors=n_rows, num_angles=f['N']-1,
                shots_per_address=64, seed=42)
            ac_fq = angles_costs(circuits_fq, toffoli_fq)
            print(f"      toffoli_per_pass = {ac_fq['toffoli_per_pass']:.1f}")
            print(f"      angles_toffoli   = {ac_fq['toffoli']:.1f}")
            print(f"      angles_qubits    = {ac_fq['qubits']} / {QUBIT_CAP}")

            metrics_fq = evaluate_inputs(inputs, rw_fq, tree, brot_val)
            resources_fq = resource_costs(inputs, circuits_fq, brot_val, toffoli_fq)
            sc_fq = score_from_metrics(metrics_fq, resources_fq)
            imp_fq = REF_DFTHCSOS / sc_fq if sc_fq < float('inf') else 0
            print(f"      SCORE = {sc_fq:,.2f} -> {imp_fq:.2f}x")

        except Exception as e:
            print(f"      fourqrom J={J}: {e}")


# ============================================================
# 9. FINAL SUMMARY — WHERE THE HEADROOM IS
# ============================================================
print("\n" + "=" * 80)
print("SECTION 9: WHERE THE HEADROOM IS")
print("=" * 80)

print(f"""
TRACK-BY-TRACK HEADROOM ANALYSIS:

INVSQRT (current ~{inv_imp:.1f}x):
  Score formula: Q * (Toffoli + T/4)
  Levers:
    - Reduce Q (qubits): hard, requires circuit redesign
    - Reduce Toffoli: architectural optimization
    - Reduce rotations: fewer rotation gates = less T overhead
    - Reduce rotation_eps: relax precision → fewer T per rotation
  Practical limit: probably ~40-45x without fundamentally new approach

DQI (current ~{dqi_imp:.1f}x):
  Score formula: R(eps) * mean_toffoli * Q^2
  Levers:
    - Reduce Q: Q^2 makes this very sensitive
    - Reduce mean_toffoli: circuit optimization
    - Reduce R(eps): improve decoder error rate
  Practical limit: probably ~85-90x (already well-optimized)

DFTHCSOS (current ~{dfth_imp:.1f}x):
  Score formula: lambda_eff * T_total * Q_total
  LOCKED (by error_2=20mHa):
    - lambda_eff (depends on E_gap and Lambda)
    - heur_T (depends on R, B, C, N, brot)
    - heur_persistent + heur_temporary (depends on shape)
  ADJUSTABLE:
    - angles_T: different circuit builders, RM codes
    - angles_qubits: affects Q_total if angles_temp > heur_temp
    - J (batch size): tradeoff between circuits size and count
    - brot: higher brot = more precision but higher Givens cost
  REQUIRES NEW FACTORIZATION:
    - Different R, B, C: change heur_T and Q fundamentally
    - Different brot: change Givens cost
    - error_2 headroom: allow refit_al to lower lambda_eff
""")

print("ANALYSIS COMPLETE.")
print("=" * 80)
