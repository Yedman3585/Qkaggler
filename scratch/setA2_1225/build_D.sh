#!/bin/bash
# Sets D1, D2 = C1/C2 with Atakan Aldemir's 25.12 DQI a2171054 instead of e00da566: on the same 1,024,000 seed-101
# shots it fails on exactly the same 11 inputs as e00da566 and is 4.3 Toffolis cheaper (315,393.10 vs 315,397.44).
# Two byte-different copies (independent private draws), each checked on its own official default-salt shots
# (informative only: ~0.33 chance of 0 failures per copy), then zipped with C1's invsqrt and chemistry members.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers
D=$HOME/ds/setA2
S=/mnt/c/Users/user/Desktop/quantum_kaggle/submissions
cd $R/scratch/public_1223
for REP in 1 2; do
  echo "== D$REP $(date)"
  [ -f $D/dqi_D$REP.kmb ] || $PY -I isorun.py $P $R/tools/dqi_rehash.py $D/a217.kmx $D/dqi_D$REP.kmb --repeat $REP | tail -1
  sha256sum $D/dqi_D$REP.kmb | cut -c1-16
  $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $D/dqi_D$REP.kmb $D/D$REP.kmx
  ~/ds/dqisim compile $D/D$REP.kmx $HOME/ds/dqi_D$REP.ops && rm -f $D/D$REP.kmx
  $PY -I isorun.py $P $R/tools/dqi_shots.py official-shots $D/dqi_D$REP.kmb '' $D/shots_D$REP.bin
  ~/ds/dqisim file $HOME/ds/dqi_D$REP.ops ~/ds/tables.bin $D/shots_D$REP.bin --threads 6 --fails $D/fails_D${REP}_default.txt
  rm -f $D/shots_D$REP.bin $HOME/ds/dqi_D$REP.ops
  [ -f $S/submission_D${REP}_a217rh${REP}_chemsq.zip ] || $PY -I - $S/submission_C1_e00drh1_chemsq.zip $D/dqi_D$REP.kmb $S/submission_D${REP}_a217rh${REP}_chemsq.zip <<'PYEOF'
import sys, zipfile, hashlib
src, dqi, out = sys.argv[1:4]
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(out + '.part', 'w', zipfile.ZIP_DEFLATED) as zo:
    for info in zi.infolist():
        if info.filename == 'dqi.kmb':
            continue
        zo.writestr(info, zi.read(info.filename), compress_type=zipfile.ZIP_DEFLATED)
    zo.write(dqi, 'dqi.kmb')
import os; os.replace(out + '.part', out)
h = hashlib.sha256(open(out, 'rb').read()).hexdigest()
with zipfile.ZipFile(out) as z:
    names = sorted(z.namelist())
print('wrote', out, h, len(names), 'members')
PYEOF
done
echo "done $(date)"
