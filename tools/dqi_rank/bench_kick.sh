#!/bin/bash
# bench_kick.sh -- kick-mode calibration on GF(2^7) (optimum 22) and GF(2^8) (tower 24) from the schoolbook start.
cd ~/dqirank && mkdir -p benchk
for n in 7 8; do
  case $n in 7) stop=22;; 8) stop=23;; esac
  for K in 2 4 8; do
    for KF in 20 300; do
      FLIP_KICK=$K FLIP_KFLIPS=$KF ./flip gf$n/tensor.txt gf$n/start_school.txt benchk/g${n}_K${K}_F$KF 1 120 20000 2 $stop > benchk/g${n}_K${K}_F$KF.log 2>&1 &
    done
  done
done
wait
for f in benchk/*.log; do echo "$f | $(grep 'new best' $f | tail -1 | cut -c1-40) | $(grep '^done: \[' $f | sed 's/.*arrivals/arrivals/')"; done
