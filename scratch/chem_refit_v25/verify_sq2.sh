#!/bin/bash
# Official chemistry verifier on the squeezed refit: our submission.npz (W, H2_I changed) + the 15 public loaders.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
PUBD=/mnt/c/Users/user/Desktop/quantum_kaggle/external/public_1223/lij_v25/unz/dfthcsos
D=$HOME/ds/chem_v25/sub_sq2; mkdir -p $D
$PY -I $R/scratch/chem_refit_v25/make_npz.py $PUBD/submission.npz $HOME/ds/chem_v25/fit_sq2.npz $D/submission.npz
cp $PUBD/angle_k_*.kmb $D/
cd $R/scratch/public_1223
echo "verify start $(date)"
$PY -I isorun.py $R/kickmix:$R/verifiers:$R/verifiers/dfthcsos $R/verifiers/dfthcsos/verify.py $D/ > $R/scratch/chem_refit_v25/verify_sq2.json 2> $R/scratch/chem_refit_v25/verify_sq2.err
echo "verify done $(date)"
sha256sum $D/submission.npz
