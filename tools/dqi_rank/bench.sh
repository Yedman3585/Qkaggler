#!/bin/bash
# bench.sh -- calibration on GF(2^6), GF(2^7), GF(2^8) from the schoolbook start (known optima 15, 22; 8: tower 24).
cd ~/dqirank && mkdir -p bench
for n in 6 7 8; do
  case $n in 6) stop=15;; 7) stop=22;; 8) stop=0;; esac
  for L in 20000 200000; do
    for s in 1 2; do
      ./flip gf$n/tensor.txt gf$n/start_school.txt bench/g${n}_L${L}_s$s $s 150 $L 2 $stop > bench/g${n}_L${L}_s$s.log 2>&1 &
    done
  done
done
wait
for f in bench/*.log; do echo "$f: $(grep -c 'new best' $f) improvements; $(tail -1 $f)"; grep 'new best' $f | tail -1; done
