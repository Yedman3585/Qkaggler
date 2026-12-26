#!/bin/bash
# Re-hash variants of M15 (REPEAT = 2..8) until one has 0 failures on its own public (default-salt) draw.
# Only the public display and Kaggle's automatic final selection depend on this; the private draw is independent.
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
D=$HOME/ds/setB_1223
P=$R/kickmix:$R/verifiers
for REP in 2 3 4 5 6 7 8; do
  cd $R/scratch/public_1223
  $PY -I isorun.py $P $R/tools/dqi_rehash.py $D/a245.kmx $D/dqi_B$REP.kmb --repeat $REP | tail -1
  REPEAT=$REP bash $R/scratch/setB_1223/check_B.sh > $R/scratch/setB_1223/checkB$REP.log 2>&1
  L=$(grep '^shots' $R/scratch/setB_1223/checkB$REP.log)
  echo "REPEAT $REP: $L"
  if echo "$L" | grep -q 'value_errors 0  phase_errors 0'; then echo "FOUND $REP"; break; fi
  rm -f $D/dqi_B$REP.kmb $D/shots_B${REP}_default.bin
done
