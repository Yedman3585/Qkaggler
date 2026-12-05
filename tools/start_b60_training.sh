#!/usr/bin/env bash
# Train a DF-THC factorization with groups of 60 rows (B <= 63 narrows the inner-prep QROAM word,
# so the verifier's formula gives Q = 390 instead of 405).  WSL, local GPU, the repo's venv.
#
#   bash tools/start_b60_training.sh R C [extra middle.py options]       e.g.  bash tools/start_b60_training.sh 20 30
#   SMOKE=1 bash tools/start_b60_training.sh 20 30                         short pipeline check
#
# Starts from the starter kit's FeMoCo 65x60x60 baseline, cuts the copies to C in each group's SVD
# basis, then drops groups in stages down to R.  Writes optimizer/runs/middle/<R>x60x<C>_b60.npz and
# a log next to it; nothing under submission/ is touched.
set -euo pipefail
R=${1:?R}; C=${2:?C}; shift 2
HERE=$(cd "$(dirname "$0")/.." && pwd)            # repository root
ROOT=$(cd "$HERE/.." && pwd)                       # quantum_kaggle/
source "$ROOT/.venv-linux/bin/activate"
export DFTHC_DATA="$HERE"                          # holds verifiers/
export DFTHC_STARTER="$ROOT/starter-kit/starter_kit"
export PYTHONPATH="$HERE/kickmix${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
INIT="$DFTHC_STARTER/baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz"

# Stages: from 65 groups down to R, never more than ~12% of the groups at a time.
STAGES=$(python - "$R" <<'EOF'
import sys
R, g, out = int(sys.argv[1]), 65, []
while g > R:
    g = max(R, int(g * 0.88))
    out.append(g)
print(' '.join(map(str, out)))
EOF
)
OUT="$HERE/optimizer/runs/middle/${R}x60x${C}_b60.npz"
mkdir -p "$(dirname "$OUT")"
if [[ "${SMOKE:-0}" == 1 ]]; then
    STEPS=(--fade 20 --stage-fit 20 --fit 40 --print-every 20)
    OUT="${OUT%.npz}_smoke.npz"
else
    STEPS=(--fade 3000 --stage-fit 4000 --fit 40000 --print-every 1000)
fi
echo "R=$R C=$C stages: $STAGES -> $OUT"
cd "$HERE/optimizer"
python -u middle.py "$R" 60 "$C" --init "$INIT" --copies "$C" --stages $STAGES \
    "${STEPS[@]}" --lr 1e-3 --lr-final 1e-5 --warmup 300 --out "$OUT" "$@" 2>&1 | tee "${OUT%.npz}.log"
