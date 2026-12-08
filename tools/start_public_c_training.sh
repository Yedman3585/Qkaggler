#!/usr/bin/env bash
# Continuous refit of the public 9x127x46 chemistry table with fewer copies C (U and w free).
# Answers: how low can error_2 go at C=46/42/40/36/32 before any rounding to b7 words?
# WSL, local GPU, the repo's venv.
#
#   bash tools/start_public_c_training.sh PUBLIC_SUBMISSION.npz "46 42 40 36 32" [extra middle.py options]
#   SMOKE=1 bash tools/start_public_c_training.sh ...          short pipeline check
#
# Writes optimizer/runs/public_c/9x127x<C>.npz and a log next to each; nothing under submission/
# is touched.  C=46 is the control (no copies dropped).
set -euo pipefail
INIT=$(realpath "${1:?public submission.npz}"); CS=${2:?"C list"}; shift 2
HERE=$(cd "$(dirname "$0")/.." && pwd)            # repository root
ROOT=$(cd "$HERE/.." && pwd)                       # quantum_kaggle/
source "$ROOT/.venv-linux/bin/activate"
export DFTHC_DATA="$HERE"                          # holds verifiers/
export DFTHC_STARTER="$ROOT/starter-kit/starter_kit"
export PYTHONPATH="$HERE/kickmix${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
C0=$(python -c "import numpy as np, sys; print(np.load(sys.argv[1])['W'].shape[2])" "$INIT")
if [[ "${SMOKE:-0}" == 1 ]]; then
    STEPS=(--fade 50 --fit 100 --print-every 50); SUF=_smoke
else
    STEPS=(--fade 3000 --fit 20000 --print-every 1000); SUF=
fi
mkdir -p "$HERE/optimizer/runs/public_c"
cd "$HERE/optimizer"
for C in $CS; do
    OUT="$HERE/optimizer/runs/public_c/9x127x${C}${SUF}.npz"
    COPIES=(); [[ "$C" -lt "$C0" ]] && COPIES=(--copies "$C" --copies-order norm)
    echo "== C=$C (from $C0) -> $OUT"
    python -u middle.py 9 127 "$C" --init "$INIT" "${COPIES[@]}" "${STEPS[@]}" \
        --lr 3e-4 --lr-final 1e-6 --warmup 300 --out "$OUT" "$@" 2>&1 | tee "${OUT%.npz}.log"
done
