#!/bin/bash
# Official chemistry verifier: our squeezed weights (npz from run_sq.sh) + Atakan Aldemir's 15 loaders (3,217 per pass).
# Success: PASS with score < 243,995,920.05 (c51abff3 on the same loaders).
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
LD=$HOME/pub1225/atakan_out/unz/dfthcsos
D=$HOME/ds/setA2/sub_sq/dfthcsos
cp $LD/angle_k_*.kmb $D/
cd $R/scratch/public_1223
echo "verify start $(date)"
$PY -I isorun.py $R/kickmix:$R/verifiers:$R/verifiers/dfthcsos $R/verifiers/dfthcsos/verify.py $D/ > $R/scratch/setA2_1225/verify_chem.json 2> $R/scratch/setA2_1225/verify_chem.err
echo "verify done $(date)"
sha256sum $D/submission.npz
