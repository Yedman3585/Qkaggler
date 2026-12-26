#!/bin/bash
# Official verifiers on the downloaded 33.91788 set (lijiancheng123 V24): chemistry, then invsqrt.
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
U=/mnt/c/Users/user/Desktop/quantum_kaggle/external/public_1223/lij_v24/unz
O=$R/scratch/public_1223/out
mkdir -p $O
cd $R/scratch/public_1223
P=$R/kickmix:$R/verifiers:$R/verifiers/dfthcsos
echo "chem start $(date)"
/usr/bin/time -v $PY -I isorun.py $P $R/verifiers/dfthcsos/verify.py $U/dfthcsos/ > $O/chem_verify.json 2> $O/chem_verify.err
echo "chem done $(date) rc=$?"
echo "invsqrt start $(date)"
/usr/bin/time -v $PY -I isorun.py $P $R/verifiers/invsqrt/verify_submission_invsqrt.py $U/invsqrt.kmb --max-workers 12 > $O/inv_verify.json 2> $O/inv_verify.err
echo "invsqrt done $(date) rc=$?"
