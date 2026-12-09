#!/usr/bin/env bash
# Continuous refit of the public 9x127xC chemistry table with fewer vectors per group B (U and w free).
# Answers: how low can error_2 go at B=111/103/95 before any rounding to b7 words?  The verifier's
# inner state preparation costs R*C*ceil((B+1)/16) Toffolis, so B<=111 saves R*C, B<=95 saves 2 R*C,
# and every dropped vector is one loader row less.
# WSL, local GPU, the repo's venv.
#
#   bash tools/start_public_b_training.sh PUBLIC_SUBMISSION.npz "127 111 103 95" [extra middle.py options]
#   SMOKE=1 bash tools/start_public_b_training.sh ...          short pipeline check
#
# Writes optimizer/runs/public_b/9x<B>x<C>.npz and a log next to each.  B=127 is the control.
set -euo pipefail
INIT=$(realpath "${1:?public submission.npz}"); BS=${2:?"B list"}; shift 2
HERE=$(cd "$(dirname "$0")/.." && pwd)            # repository root
ROOT=$(cd "$HERE/.." && pwd)                       # quantum_kaggle/
source "$ROOT/.venv-linux/bin/activate"
export DFTHC_DATA="$HERE"                          # holds verifiers/
export DFTHC_STARTER="$ROOT/starter-kit/starter_kit"
export PYTHONPATH="$HERE/kickmix${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
read -r R0 B0 C0 < <(python -c "import numpy as np, sys; print(*np.load(sys.argv[1])['W'].shape)" "$INIT")
if [[ "${SMOKE:-0}" == 1 ]]; then
    STEPS=(--fade 50 --fit 100 --print-every 50); SUF=_smoke
else
    STEPS=(--fade ${FADE:-3000} --fit ${FIT:-20000} --print-every 1000); SUF=
fi
mkdir -p "$HERE/optimizer/runs/public_b"
cd "$HERE/optimizer"
for B in $BS; do
    OUT="$HERE/optimizer/runs/public_b/${R0}x${B}x${C0}${SUF}.npz"
    BASES=(); [[ "$B" -lt "$B0" ]] && BASES=(--bases "$B")
    echo "== B=$B (from $B0) -> $OUT"
    python -u middle.py "$R0" "$B" "$C0" --init "$INIT" "${BASES[@]}" "${STEPS[@]}" \
        --lr 3e-4 --lr-final 1e-6 --warmup 300 --out "$OUT" "$@" 2>&1 | tee "${OUT%.npz}.log"
done
