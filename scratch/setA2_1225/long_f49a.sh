#!/bin/bash
# f49a1192 (goodpjw2008 v39 / Atakan Aldemir V2) failure rate on the same 1,024,000 dqisim shots (seed 101) as
# deb7a173 (13 failures), M15 a245d193 (11) and d856de9b (4).  kmb -> kmx -> ops first.
set -e
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers
D=$HOME/ds/setA2
cd $R/scratch/public_1223
[ -f $HOME/ds/dqi_f49a.ops ] || { $PY -I isorun.py $P $R/scratch/setB_1223/tokmx.py $HOME/pub1225/goodpjw_out/unz/dqi.kmb $D/f49a.kmx; ~/ds/dqisim compile $D/f49a.kmx $HOME/ds/dqi_f49a.ops; rm -f $D/f49a.kmx; }
cd ~/ds
echo "start $(date)"
./dqisim run dqi_f49a.ops tables.bin 1024000 101 --threads 6 --fails setA2/fails_f49a_s101.txt
echo "done $(date)"
