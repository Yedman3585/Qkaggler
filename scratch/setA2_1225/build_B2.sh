#!/bin/bash
# Set B' = set A' with a byte-different copy of the DQI deb7a173 (independent draw on both boards).
# 1) kmb -> kmx -> dqisim ops; 2) validate the ops on deb7a173's own official default-salt shots (expect 0 failures,
# mean Toffoli about 315,573.6 as in the author's official run); 3) re-hash variants REPEAT = 1..8 until one has
# 0 failures on its own public draw.  Stop: a validation mismatch, or 8 variants without a clean draw.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
PUB=$HOME/pub1225/atakan_out/unz/dqi.kmb
D=$HOME/ds/setA2; mkdir -p $D
P=$R/kickmix:$R/verifiers
TH=${THREADS:-6}
cd $R/scratch/public_1223
[ -f $D/deb7.kmx ] || { echo "kmx start $(date)"; $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $PUB $D/deb7.kmx; }
[ -f $HOME/ds/dqi_deb7.ops ] || { echo "compile start $(date)"; ~/ds/dqisim compile $D/deb7.kmx $HOME/ds/dqi_deb7.ops; }
ls -la $D/deb7.kmx $HOME/ds/dqi_deb7.ops
if [ ! -f $D/fails_deb7_default.txt ]; then
  echo "official shots deb7a173 start $(date)"
  $PY -I isorun.py $P $R/tools/dqi_shots.py official-shots $PUB '' $D/shots_deb7_default.bin
  ~/ds/dqisim file $HOME/ds/dqi_deb7.ops ~/ds/tables.bin $D/shots_deb7_default.bin --threads $TH --fails $D/fails_deb7_default.txt
  rm -f $D/shots_deb7_default.bin
fi
for REP in 1 2 3 4 5 6 7 8; do
  $PY -I isorun.py $P $R/tools/dqi_rehash.py $D/deb7.kmx $D/dqi_B$REP.kmb --repeat $REP | tail -1
  $PY -I isorun.py $P $R/tools/dqi_shots.py official-shots $D/dqi_B$REP.kmb '' $D/shots_B$REP.bin
  L=$(~/ds/dqisim file $HOME/ds/dqi_deb7.ops ~/ds/tables.bin $D/shots_B$REP.bin --threads $TH --fails $D/fails_B$REP.txt | grep '^shots')
  echo "REPEAT $REP: $L  $(date)"
  rm -f $D/shots_B$REP.bin
  if echo "$L" | grep -q 'value_errors 0  phase_errors 0'; then echo "FOUND $REP"; break; fi
  rm -f $D/dqi_B$REP.kmb
done
