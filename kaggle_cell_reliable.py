#!/usr/bin/env python
"""
RELIABLE dfthcsos pipeline — run on original ahoirg 9x143x42.
No TOML, no recipe bugs. Each step is a direct subprocess call
with arguments verified against the source code.
"""
import subprocess, sys, os, json, glob
from pathlib import Path

os.chdir('/kaggle/working')
REPO = Path('/kaggle/working/Qkaggler/optimizer')
OUT  = Path('/kaggle/working/finish_ahoirg')
OUT.mkdir(exist_ok=True)

# Find the ahoirg factorization (the original 9x143x42)
candidates = sorted(glob.glob('/kaggle/input/**/ahoirg*.npz', recursive=True))
if not candidates:
    candidates = sorted(glob.glob('/kaggle/working/strat1_shrink/shrink/9x143x42.npz'))
if not candidates:
    candidates = sorted(glob.glob('/kaggle/input/**/*143*42*.npz', recursive=True))

print("Found candidates:", candidates)
assert candidates, "No ahoirg / 9x143x42 factorization found!"
INPUT = candidates[0]
print(f"Using: {INPUT}")

import numpy as np
with np.load(INPUT) as z:
    keys = list(z.files)
    print(f"Keys: {keys}")
    if 'W' in z.files:
        W = z['W']
        print(f"Shape: R={W.shape[0]}, B={W.shape[1]}, C={W.shape[2]}")

def run(cmd, label):
    print(f"\n{'='*60}")
    print(f"STEP: {label}")
    print(f"CMD:  {' '.join(cmd)}")
    print(f"{'='*60}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO))
    if r.returncode != 0:
        print(f"\n*** FAILED: {label} (exit code {r.returncode}) ***")
        sys.exit(1)
    print(f"done: {label}", flush=True)

BROT = '8'
ROUNDED   = str(OUT / 'rounded.npz')
POLISHED  = str(OUT / 'polished.npz')
REFINED   = str(OUT / 'refined.npz')
REFIT     = str(OUT / 'refit.npz')
SUBMISSION = str(OUT / 'submission')

# 1. Quantize (round angles to 8-bit)
run([sys.executable, '-u', 'quantize.py', INPUT, ROUNDED,
     '--brot', BROT],
    'quantize (round to 8-bit)')

# 2. Polish (coordinate descent on words)
# polish_words.py accepts --sweeps (NOT --passes!)
run([sys.executable, '-u', 'polish_words.py', ROUNDED, POLISHED,
     '--brot', BROT, '--sweeps', '3'],
    'polish (coordinate descent, 3 sweeps)')

# 3. Refine (optimize angle_words + one-body)
run([sys.executable, '-u', 'refine.py', POLISHED, REFINED,
     '--brot', BROT, '--maxiter', '500'],
    'refine (500 iterations)')

# 4. Refit (trade error budget for lambda_eff)
run([sys.executable, '-u', 'refit_weights.py', REFINED, REFIT,
     '--target', '19.92', '--maxiter', '3000'],
    'refit (target lambda_eff=19.92)')

# 5. Build circuits with fourqrom
run([sys.executable, '-u', 'build.py', REFIT, SUBMISSION,
     '--brot', BROT, '--qrom', 'four', '--shots', '64',
     '--json', str(OUT / 'result.json')],
    'build (fourqrom, 64 shots)')

# 6. Report
result_path = OUT / 'result.json'
if result_path.exists():
    res = json.loads(result_path.read_text())
    print(f"\n{'='*60}")
    print(f"SUCCESS!")
    print(f"Score:       {res['score']:,.0f}")
    print(f"Improvement: {res['improvement']:.2f}x")
    print(f"lambda_eff:  {res['lambda_eff']:.4f}")
    print(f"error_1:     {res['error_1_mHa']:.4f} mHa")
    print(f"error_2:     {res['error_2_mHa']:.4f} mHa")
    print(f"Toffoli:     {res['toffoli']:,}")
    print(f"Qubits:      {res['qubits']}")
    print(f"Angles T:    {res['angles_toffoli']:,}")
    print(f"{'='*60}")
else:
    print("\n*** No result.json -- build was rejected ***")
    for f in sorted(OUT.rglob('*')):
        if f.is_file():
            print(f"  {f} ({f.stat().st_size:,} bytes)")
