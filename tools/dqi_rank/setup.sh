#!/bin/bash
# setup.sh -- build flip and the GF(2^n) tensors/starts in ~/dqirank (WSL).
set -e
SRC=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/tools/dqi_rank
W=~/dqirank
mkdir -p $W
cp $SRC/flip.cpp $SRC/mkstart.py $W/
cd $W
g++ -O2 -march=native -Wall -o flip flip.cpp
for n in 4 5 6 7 8 12; do python3 mkstart.py $n gf$n; done
