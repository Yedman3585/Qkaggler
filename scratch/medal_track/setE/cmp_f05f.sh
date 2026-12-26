#!/bin/bash
# 26.12: f05f4d57 (Atakan Aldemir V14 DQI = a2171054 conjugated by a coordinate map, 0 Toffoli change) — compile to
# dqisim ops and rerun the 4,096,000-shot seed-202 panel; compare the failing shots with a2171054 (~/ds/medal/rev/fails_s202.txt).
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers
W=$HOME/pub1226d/work; mkdir -p $W
SRC=$HOME/pub1226d/atakanaldemir_qcc-phase-checks-and-shorter-xor-networks/submission.zip
echo "start $(date)"
[ -f $W/f05f.kmb ] || unzip -p $SRC dqi.kmb > $W/f05f.kmb
sha256sum $W/f05f.kmb
cd $R/scratch/public_1223
[ -f ~/ds/dqi_f05f.ops ] || { $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $W/f05f.kmb $W/f05f.kmx && ~/ds/dqisim compile $W/f05f.kmx ~/ds/dqi_f05f.ops && rm -f $W/f05f.kmx; }
ls -la ~/ds/dqi_f05f.ops
echo "compiled $(date)"
~/ds/dqisim run ~/ds/dqi_f05f.ops $HOME/ds/tables.bin 4096000 202 --threads 16 --fails $W/fails_f05f_s202.txt > $W/sim_f05f_s202.log 2>&1
cat $W/sim_f05f_s202.log
echo "== a2171054 seed 202"; cat ~/ds/medal/rev/sim_s202.log
diff <(cut -d" " -f1 $W/fails_f05f_s202.txt | sort -n) <(cut -d" " -f1 ~/ds/medal/rev/fails_s202.txt | sort -n) && echo "SAME FAILING SHOTS" || echo "DIFFERENT FAILING SHOTS"
echo "done $(date)"
