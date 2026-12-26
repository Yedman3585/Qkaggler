#!/bin/bash
# Sets C1, C2 = A' with two byte-different copies of lightningv08's DQI e00da566 (V23): same failure set as
# f49a1192/8cc4841a on the seed-101 shots (11 per 1,024,000), 183 fewer Toffolis than f49a1192.  Each copy gets an
# independent private draw.  Validate the ops on e00da566's own official default-salt shots first (expect 0 failures,
# mean about 315,396 as in the official run 304,334,620,737.56), then write the two re-hashed kmb.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
PUB=$HOME/pub1225/out_lightningv08/unz/dqi.kmb
D=$HOME/ds/setA2
P=$R/kickmix:$R/verifiers
cd $R/scratch/public_1223
[ -f $D/e00d.kmx ] || $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $PUB $D/e00d.kmx
echo "official shots e00da566 $(date)"
$PY -I isorun.py $P $R/tools/dqi_shots.py official-shots $PUB '' $D/shots_e00d_default.bin
~/ds/dqisim file $HOME/ds/dqi_e00d.ops ~/ds/tables.bin $D/shots_e00d_default.bin --threads 6 --fails $D/fails_e00d_default.txt
rm -f $D/shots_e00d_default.bin
for REP in 1 2; do
  $PY -I isorun.py $P $R/tools/dqi_rehash.py $D/e00d.kmx $D/dqi_C$REP.kmb --repeat $REP | tail -1
done
rm -f $D/e00d.kmx
echo "done $(date)"
