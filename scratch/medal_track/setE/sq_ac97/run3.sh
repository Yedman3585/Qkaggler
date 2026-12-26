#!/bin/bash
# 26.12 step 3: projected-gradient valley descent from ac97465f at its own margins (valley.py), then the official
# formulas.  Success: official lambda_eff < 46.86209255178623 - 1e-10 with e1, e2 margins >= 4e-13 Ha and
# E_gap margin >= 2.7e-12 Ha.  Stop: no feasible step, or the face / assignment is left.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
JPY=$HOME/venv-jax/bin/python
ISO="$PY -I $R/scratch/public_1223/isorun.py $R/kickmix:$R/verifiers:$R/tools"
D=$HOME/ds/sq_ac97; AC97=$HOME/pub1226c/kv18_x/dfthcsos/submission.npz
TAG=${TAG:-v1}
export JAX_PLATFORMS=cpu
$JPY $R/scratch/medal_track/setE/sq_ac97/valley.py $D/model_ac97.npz --fail $HOME/ds/chem_v25/fit_sq.npz \
    --iters ${ITERS:-6} --out $D/fit_$TAG.npz $EXTRA
mkdir -p $D/sub_$TAG/dfthcsos
$PY -I $R/scratch/chem_refit_v25/make_npz.py $AC97 $D/fit_$TAG.npz $D/sub_$TAG/dfthcsos/submission.npz
$ISO $R/tools/chem_wfit.py check $D/sub_$TAG/dfthcsos/submission.npz
