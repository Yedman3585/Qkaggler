#!/bin/bash
# Atakan Aldemir's 25.12 DQI a2171054 ("Phase Checks and Shorter XOR Networks"): official default-salt run 0 failures,
# mean 315,392.99 (3.35 below e00da566).  1) validate our ops on its exact official default-salt shots (expect 0
# failures, mean 315,392.99); 2) failure count on the same 1,024,000 seed-101 shots as e00da566 (11).
# Decision: <= 11 failures -> a2171054 replaces e00da566 in the final pair (re-hash copies); > 11 -> keep e00da566.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers
PUB=$HOME/pub1225c/atakanaldemir_qcc-phase-checks-and-shorter-xor-networks/unz/dqi.kmb
D=$HOME/ds/setA2
cd $R/scratch/public_1223
echo "start $(date)"
[ -f $D/a217.kmx ] || $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $PUB $D/a217.kmx
[ -f $HOME/ds/dqi_a217.ops ] || ~/ds/dqisim compile $D/a217.kmx $HOME/ds/dqi_a217.ops
echo "official shots a2171054 $(date)"
$PY -I isorun.py $P $R/tools/dqi_shots.py official-shots $PUB '' $D/shots_a217_default.bin
~/ds/dqisim file $HOME/ds/dqi_a217.ops ~/ds/tables.bin $D/shots_a217_default.bin --threads 6 --fails $D/fails_a217_default.txt
rm -f $D/shots_a217_default.bin
cd ~/ds
echo "== a217 long start $(date)"
./dqisim run dqi_a217.ops tables.bin 1024000 101 --threads 6 --fails setA2/fails_a217_s101.txt
echo "done $(date)"
