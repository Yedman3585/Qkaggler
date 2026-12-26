#!/bin/bash
# The exact 102,400 official shots of M15 a245d193 at the default salt, through dqisim.
# Expected (official verifier, reported by maoxin123 and lijiancheng123): 0 failed shots, mean Toffoli ~315,700.7.
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
U=/mnt/c/Users/user/Desktop/quantum_kaggle/external/public_1223/lij_v24/unz
cd $R/scratch/public_1223
echo "shots start $(date)"
$PY -I isorun.py $R/kickmix:$R/verifiers $R/tools/dqi_shots.py official-shots $U/dqi.kmb '' ~/ds/shots_a245_default.bin
echo "sim start $(date)"
~/ds/dqisim file ~/ds/dqi_a245.ops ~/ds/tables.bin ~/ds/shots_a245_default.bin --threads 14 --fails ~/ds/fails_a245_default.txt
echo "done $(date)"
