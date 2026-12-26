#!/bin/bash
# 26.12 step 5: the same guarded valley search, started from kozykappa's 91462ab8 (V36 table, official
# 243,730,211.98258543, lambda_eff 46.86209255175157, e1/e2 margins 4.0e-13, E_gap margin 2.72e-12).
# Success: official lambda_eff < 46.86209255175157 with e1, e2 margins >= 4e-13 Ha and E_gap margin >= 2.7e-12 Ha
# (then the official verifier with kirilltym's loaders).  Stop: no feasible step, or the face / assignment is left.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
JPY=$HOME/venv-jax/bin/python
ISO="$PY -I $R/scratch/public_1223/isorun.py $R/kickmix:$R/verifiers:$R/tools"
D=$HOME/ds/sq_9146; mkdir -p $D
BASE=$HOME/x5chem/run_9146_kt/dfthcsos/submission.npz
TAG=${TAG:-k1}
export JAX_PLATFORMS=cpu
sha256sum $BASE | cut -c1-16
[ -f $D/model_9146.npz ] || $ISO $R/tools/chem_wfit.py dump $BASE $D/model_9146.npz
echo "== check base"; $ISO $R/tools/chem_wfit.py check $BASE
$JPY $R/scratch/medal_track/setE/sq_ac97/valley2.py $D/model_9146.npz --fail $HOME/ds/chem_v25/fit_sq.npz --fmin ${FMIN:-1e-7} \
    --iters ${ITERS:-6} --out $D/fit_$TAG.npz $EXTRA
mkdir -p $D/sub_$TAG/dfthcsos
$PY -I $R/scratch/chem_refit_v25/make_npz.py $BASE $D/fit_$TAG.npz $D/sub_$TAG/dfthcsos/submission.npz
$ISO $R/tools/chem_wfit.py check $D/sub_$TAG/dfthcsos/submission.npz
