#!/bin/bash
# run12.sh -- main GF(2^12) search: 14 kick-mode walks for SECS seconds (default 7200), success = verified rank <= 41.
SECS=${1:-7200}
cd ~/dqirank && cp /mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/tools/dqi_rank/flip.cpp . && g++ -O2 -march=native -Wall -o flip flip.cpp || exit 1
mkdir -p run12
T=gf12/tensor.txt
go() {  # name start seed K KF L
  FLIP_REPORT=600 FLIP_KICK=$4 FLIP_KFLIPS=$5 ./flip $T gf12/$2.txt run12/$1 $3 $SECS $6 2 0 > run12/$1.log 2>&1 &
}
go a01 start_t8_0 101 2 20 20000
go a02 start_t8_1 102 4 20 20000
go a03 start_t8_2 103 4 300 20000
go a04 start_t8_3 104 8 300 20000
go a05 start_t8_4 105 8 3000 20000
go a06 start_t8_5 106 16 300 20000
go a07 start_t8_6 107 16 3000 200000
go a08 start_t8_7 108 4 300 200000
go a09 start_t8_0 109 8 20 200000
go a10 start_t8_1 110 2 300 200000
go a11 start_t8_2 111 12 1000 50000
go a12 start_t8_3 112 6 100 50000
go s13 start_school 113 4 300 20000
go s14 start_school 114 8 300 20000
date
wait
date
for f in run12/*.log; do echo "$f: $(grep 'new best' $f | tail -1 | cut -c1-36) | $(grep '^done: best' $f)"; done
ls run12/*_r4[01]*.txt run12/*_r3*.txt 2>/dev/null
