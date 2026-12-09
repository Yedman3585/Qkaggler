#!/usr/bin/env bash
# Annealed soft rounding (optimizer/softround.py) of a continuous DF-THC structure to b7 words, on the local GPU.
#   bash tools/start_softround.sh STRUCTURE.npz OUT.npz [softround.py options]
set -euo pipefail
IN=$(realpath "${1:?structure npz}"); OUT=$(realpath -m "${2:?out npz}"); shift 2
HERE=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(cd "$HERE/.." && pwd)
source "$ROOT/.venv-linux/bin/activate"
export DFTHC_DATA="$HERE"
export DFTHC_STARTER="$ROOT/starter-kit/starter_kit"
export PYTHONPATH="$HERE/kickmix${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$(dirname "$OUT")"
cd "$HERE/optimizer"
python -u softround.py "$IN" "$OUT" "$@" 2>&1 | tee "${OUT%.npz}.log"
