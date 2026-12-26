#!/bin/bash
# Weight refit of the public 33.93702 chemistry table 0fd9ad9c at fixed words and loaders (only W and H2_I change).
# Success: best feasible lambda_eff < 46.862092599513026 at the public's own margins (1e-6 mHa, 1e-9 Ha),
# then the official verifier passes with score < 244,109,795.1810493.  Stop: no feasible improvement after the run.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
JPY=$HOME/venv-jax/bin/python
PUB=/mnt/c/Users/user/Desktop/quantum_kaggle/external/public_1223/lij_v25/unz/dfthcsos/submission.npz
D=$HOME/ds/chem_v25; mkdir -p $D
cd $R/scratch/public_1223
[ -f $D/model.npz ] || $PY -I isorun.py $R/kickmix:$R/verifiers:$R/tools $R/tools/chem_wfit.py dump $PUB $D/model.npz
cd $R
echo "alfit start $(date)"
$JPY $R/tools/chem_alfit.py $D/model.npz --out $D/fit1.npz --margin 1e-6 --gap-margin 1e-9 --outer ${OUTER:-30} --inner ${INNER:-400} --scale ${SCALE:-1e-5}
echo "alfit done $(date)"
$PY -I $R/scratch/chem_refit_v25/make_npz.py $PUB $D/fit1.npz $D/sub1/submission.npz 2>/dev/null || { mkdir -p $D/sub1; $PY -I $R/scratch/chem_refit_v25/make_npz.py $PUB $D/fit1.npz $D/sub1/submission.npz; }
cd $R/scratch/public_1223
$PY -I isorun.py $R/kickmix:$R/verifiers:$R/tools $R/tools/chem_wfit.py check $D/sub1/submission.npz
