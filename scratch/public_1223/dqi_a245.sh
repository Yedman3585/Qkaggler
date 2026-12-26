#!/bin/bash
# dqisim on the public M15 DQI a245d193: export to ops, then the same 1,024,000 shots (seed 101) as the 6 Dec runs.
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
U=/mnt/c/Users/user/Desktop/quantum_kaggle/external/public_1223/lij_v24/unz
cd $R/scratch/public_1223
echo "export start $(date)"
/usr/bin/time -v $PY -I isorun.py $R/kickmix:$R/verifiers $R/tools/dqi_export_ops.py $U/dqi.kmb ~/ds/dqi_a245.ops --dqisim ~/ds/dqisim 2>&1 | grep -E "declared|Elapsed|Maximum resident|Error|error" 
echo "export done $(date)"
ls -la ~/ds/dqi_a245.ops
echo "run start $(date)"
~/ds/dqisim run ~/ds/dqi_a245.ops ~/ds/tables.bin 1024000 101 --threads 14 --fails ~/ds/fails_a245.txt
echo "run done $(date)"
cat ~/ds/fails_a245.txt
