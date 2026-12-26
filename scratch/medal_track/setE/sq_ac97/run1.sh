#!/bin/bash
# 26.12: can our weights (5c13661a) beat ac97465f (Kaliden v18, 0.04753) at the same e1/e2/E_gap margins?
# Step 1: dump both models, official-formula check of both.  Step 2: squeeze 5c13661a to ac97465f's margins.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
ISO="$PY -I $R/scratch/public_1223/isorun.py $R/kickmix:$R/verifiers:$R/tools"
D=$HOME/ds/sq_ac97; mkdir -p $D
OURS=$HOME/ds/setA2/sub_sq/dfthcsos/submission.npz
AC97=$HOME/pub1226c/kv18_x/dfthcsos/submission.npz
sha256sum $OURS $AC97 | cut -c1-16
[ -f $D/model_5c13.npz ] || $ISO $R/tools/chem_wfit.py dump $OURS $D/model_5c13.npz
[ -f $D/model_ac97.npz ] || $ISO $R/tools/chem_wfit.py dump $AC97 $D/model_ac97.npz
echo "== check ours"; $ISO $R/tools/chem_wfit.py check $OURS
echo "== check ac97"; $ISO $R/tools/chem_wfit.py check $AC97
