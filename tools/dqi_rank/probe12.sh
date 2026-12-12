#!/bin/bash
# probe12.sh -- 60 s probes of the walk around the rank-42 tower scheme: how far plus transitions take it.
cd ~/dqirank && cp /mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/tools/dqi_rank/flip.cpp . && g++ -O2 -march=native -Wall -o flip flip.cpp || exit 1
mkdir -p probe
for pm in 2 4 8 16; do
  for L in 2000 50000; do
    ./flip gf12/tensor.txt gf12/start_t8_0.txt probe/p${pm}_L$L 7 60 $L $pm 41 > probe/p${pm}_L$L.log 2>&1 &
  done
done
wait
for f in probe/*.log; do echo "$f: $(tail -1 $f)"; done
