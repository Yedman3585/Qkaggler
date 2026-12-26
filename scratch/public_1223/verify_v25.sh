#!/bin/bash
# Official invsqrt verifier on the 33.93702 set (lijiancheng123 V25).  Its DQI (a245d193) and chemistry
# (0fd9ad9c + loaders) are byte-identical to the 33.91788 set already verified by verify_lij.sh.
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
U=/mnt/c/Users/user/Desktop/quantum_kaggle/external/public_1223/lij_v25/unz
O=$R/scratch/public_1223/out
cd $R/scratch/public_1223
P=$R/kickmix:$R/verifiers:$R/verifiers/dfthcsos
echo "invsqrt start $(date)"
/usr/bin/time -v $PY -I isorun.py $P $R/verifiers/invsqrt/verify_submission_invsqrt.py $U/invsqrt.kmb --max-workers 12 > $O/inv_verify_v25.json 2> $O/inv_verify_v25.err
echo "invsqrt done $(date) rc=$?"
