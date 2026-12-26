#!/bin/bash
# 26.12 step 2: squeeze our 5c13661a weights to ac97465f's margins (e1, e2 ~4e-13 Ha, E_gap ~2.7e-12 Ha).
# Success: official lambda_eff < 46.86209255178623 (ac97465f) at margins >= ac97465f's.  Stop: assignment flip / face left.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
JPY=$HOME/venv-jax/bin/python
ISO="$PY -I $R/scratch/public_1223/isorun.py $R/kickmix:$R/verifiers:$R/tools"
D=$HOME/ds/sq_ac97; OURS=$HOME/ds/setA2/sub_sq/dfthcsos/submission.npz
E1=${E1:-19.9999999996}; E2=${E2:-19.9999999996}; GM=${GM:-2.72e-12}; TAG=${TAG:-a}
export JAX_PLATFORMS=cpu
$JPY $R/scratch/medal_track/setE/sq_ac97/squeeze3.py $D/model_5c13.npz --fail $HOME/ds/chem_v25/fit_sq.npz \
    --e1 $E1 --e2 $E2 --gap-margin $GM --steps 4 --out $D/fit_$TAG.npz
mkdir -p $D/sub_$TAG/dfthcsos
$PY -I $R/scratch/chem_refit_v25/make_npz.py $OURS $D/fit_$TAG.npz $D/sub_$TAG/dfthcsos/submission.npz
$ISO $R/tools/chem_wfit.py check $D/sub_$TAG/dfthcsos/submission.npz
