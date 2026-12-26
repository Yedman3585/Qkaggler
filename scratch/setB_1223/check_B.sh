#!/bin/bash
# B's own 102,400 official default-salt shots, simulated by dqisim with the M15 ops (B = M15 + "X q214; X q214").
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
D=$HOME/ds/setB_1223
REP=${REPEAT:-1}
cd $R/scratch/public_1223
echo "shots start $(date)"
$PY -I isorun.py $R/kickmix:$R/verifiers $R/tools/dqi_shots.py official-shots $D/dqi_B$REP.kmb '' $D/shots_B${REP}_default.bin
echo "sim start $(date)"
~/ds/dqisim file ~/ds/dqi_a245.ops ~/ds/tables.bin $D/shots_B${REP}_default.bin --threads 14 --fails $D/fails_B${REP}_default.txt
echo "done $(date)"
