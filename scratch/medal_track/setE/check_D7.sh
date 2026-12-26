#!/bin/bash
# check_D7.sh (26.12 evening): D7's DQI 509f6a93 (= 316ce3d9 + 3 x "X q377; X q377") on its own 102,400 official
# default-salt shots, simulated by dqisim (the official verifier dies of std::bad_alloc in reaction_depth() on 1 GB
# circuits in WSL).  The default-salt result is informative only: the private salt draws other shots.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers
W=$HOME/ds/d7
cd $R/scratch/public_1223
echo "kmx $(date)"
{ cat $W/src/dqi316.kmx; for i in 1 2 3; do printf 'X q377\nX q377\n'; done; } > $W/rh3.kmx
echo "compile $(date)"
~/ds/dqisim compile $W/rh3.kmx $W/dqi_rh3.ops
rm -f $W/rh3.kmx
echo "shots $(date)"
$PY -I isorun.py $P $R/tools/dqi_shots.py official-shots $W/dqi_316rh3.kmb '' $W/shots_rh3_default.bin
echo "sim $(date)"
~/ds/dqisim file $W/dqi_rh3.ops ~/ds/tables.bin $W/shots_rh3_default.bin --threads 12 --fails $W/fails_rh3_default.txt
echo "done $(date)"
