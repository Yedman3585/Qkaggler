#!/bin/bash
# Failure rates of the other public DQI blocks on the same 1,024,000 dqisim shots (seed 101):
# 8cc4841a (the 33.94354 block) and e00da566 (lightningv08 V23, the 33.953 lottery cluster).
# Waits for long_f49a.sh to finish first.  Ops files are deleted after each run (3.3 GB each).
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers
D=$HOME/ds/setA2
while ! grep -q '^done' $D/long_f49a.log 2>/dev/null; do sleep 30; done
for pair in "8cc4:out_mizeroluckygall" "e00d:out_lightningv08"; do
  n=${pair%%:*}; src=$HOME/pub1225/${pair##*:}/unz/dqi.kmb
  cd $R/scratch/public_1223
  $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $src $D/$n.kmx && ~/ds/dqisim compile $D/$n.kmx $HOME/ds/dqi_$n.ops && rm -f $D/$n.kmx
  cd ~/ds
  echo "== $n start $(date)"
  ./dqisim run dqi_$n.ops tables.bin 1024000 101 --threads 6 --fails setA2/fails_${n}_s101.txt
  echo "== $n done $(date)"
done
