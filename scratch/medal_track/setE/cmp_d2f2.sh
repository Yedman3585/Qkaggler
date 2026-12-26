#!/bin/bash
# Compile d2f29d7d (OpenSalt V11 DQI) to dqisim ops and compare with e00da566 ops after dropping X ops.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers
W=$HOME/pub1226b/work
mkdir -p $W
cd $R/scratch/public_1223
echo "start $(date)"
[ -f $W/d2f2.ops ] || { $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $HOME/pub1226b/opensalt_x/dqi.kmb $W/d2f2.kmx && ~/ds/dqisim compile $W/d2f2.kmx $W/d2f2.ops && rm -f $W/d2f2.kmx; }
ls -la $W/d2f2.ops ~/ds/dqi_e00d.ops
echo "done $(date)"
SP=$(dirname $0)
for f in $W/d2f2.ops ~/ds/dqi_e00d.ops; do $PY -I $SP/noxhash.py $R/scratch/medal_track $f; done
echo "hash done $(date)"
