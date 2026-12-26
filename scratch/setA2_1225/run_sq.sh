#!/bin/bash
# Squeeze the public chemistry weights c51abff3 (goodpjw2008 v39) at fixed words: e2 and E_gap margins
# 1e-11 Ha -> ~2-3e-12 Ha, e1 kept (its eigenvector part is the least reproducible across BLAS builds).
# Success: lambda_eff < 46.86209255305696 with the official verifier PASS on Atakan Aldemir's 15 loaders.
# Stop: assignment flips or the sign face is left (squeeze2 asserts), or the verifier fails.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
JPY=$HOME/venv-jax/bin/python
PUB=$HOME/pub1225/goodpjw_out/unz/dfthcsos/submission.npz
D=$HOME/ds/setA2; mkdir -p $D
cd $R/scratch/public_1223
[ -f $D/model_c51a.npz ] || $PY -I isorun.py $R/kickmix:$R/verifiers:$R/tools $R/tools/chem_wfit.py dump $PUB $D/model_c51a.npz
cd $D
export JAX_PLATFORMS=cpu
E2=${E2:-19.999999998}
$JPY $R/scratch/chem_refit_v25/squeeze2.py $D/model_c51a.npz --fail $HOME/ds/chem_v25/fit_sq.npz --e2 $E2 --steps 4 --out $D/fit_c51a_sq.npz
mkdir -p $D/sub_sq/dfthcsos
$PY -I $R/scratch/chem_refit_v25/make_npz.py $PUB $D/fit_c51a_sq.npz $D/sub_sq/dfthcsos/submission.npz
cd $R/scratch/public_1223
$PY -I isorun.py $R/kickmix:$R/verifiers:$R/tools $R/tools/chem_wfit.py check $D/sub_sq/dfthcsos/submission.npz
