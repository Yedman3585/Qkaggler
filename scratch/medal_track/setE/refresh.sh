#!/bin/bash
# Daily medal-track refresh (26.12): new leaderboard snapshot, diff against the previous one, newest and best public
# notebooks.  Read-only on Kaggle (downloads only).  Usage: bash refresh.sh [PREVIOUS_LB_CSV]
#   writes ~/lb_<UTC stamp>/ and prints: line ranks, teams above thresholds, changed teams, biggest blocks,
#   then the 25 most recently run and the 15 best-scoring competition notebooks.
set -e
K=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/kaggle
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
H=$(cd "$(dirname "$0")" && pwd)
C=google-verifiable-quantum-circuit-compilation
STAMP=$(date -u +%Y%m%d_%H%M)
OUT=~/lb_$STAMP; mkdir -p $OUT; cd $OUT
$K competitions leaderboard $C --download -p . -q 2>&1 | grep -v Warning || true
unzip -o -q ./*.zip
NEW=$(ls $OUT/*.csv)
PREV=${1:-$(ls -t ~/lb_*/*.csv ~/lb1226c/*.csv 2>/dev/null | grep -v "$NEW" | head -1)}
echo "new $NEW"; echo "prev $PREV"
$PY -I $H/lbdiff.py "$PREV" "$NEW"
echo; echo "== most recently run notebooks"
$K kernels list --competition $C --sort-by dateRun --page-size 25 2>&1 | grep -v Warning
echo; echo "== best-scoring notebooks"
$K kernels list --competition $C --sort-by scoreDescending --page-size 15 2>&1 | grep -v Warning
