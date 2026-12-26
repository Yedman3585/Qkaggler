#!/bin/bash
# Set B = set A with a byte-different copy of the M15 DQI (independent private-salt draw).
# Success: official DQI verifier PASS on B's own default-salt shots, then zip B with only dqi.kmb replaced.
# A variant with failures on its public draw is still valid; REPEAT>1 gives the next variant.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
PUB=/mnt/c/Users/user/Desktop/quantum_kaggle/external/public_1223/lij_v25/unz/dqi.kmb
D=$HOME/ds/setB_1223; mkdir -p $D
REP=${REPEAT:-1}
P=$R/kickmix:$R/verifiers
cd $R/scratch/public_1223
[ -f $D/a245.kmx ] || { echo "kmx start $(date)"; $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $PUB $D/a245.kmx; }
grep -m3 -n "q214" $D/a245.kmx | head -3
echo "rehash start $(date)"
$PY -I isorun.py $P $R/tools/dqi_rehash.py $D/a245.kmx $D/dqi_B$REP.kmb --repeat $REP
echo "verify start $(date)"
/usr/bin/time -v $PY -I isorun.py $P $R/verifiers/dqi/verify_submission_dqi.py $D/dqi_B$REP.kmb > $D/verify_B$REP.json 2> $D/verify_B$REP.err
echo "verify done $(date)"
cat $D/verify_B$REP.json | head -40
