#!/bin/bash
# run24.sh -- GF(2^24) search from the rank-99 GF(16)^6 tower start on 2 spare cores; success = verified rank <= 98.
SECS=${1:-6300}
cd ~/dqirank && mkdir -p run24
go() {  # name seed K KF L
  FLIP_REPORT=600 FLIP_KICK=$3 FLIP_KFLIPS=$4 ./flip gf24/tensor.txt gf24/start_tower.txt run24/$1 $2 $SECS $5 2 0 > run24/$1.log 2>&1 &
}
go b01 201 4 300 20000
go b02 202 8 300 50000
date
wait
date
for f in run24/*.log; do echo "$f: $(grep 'new best' $f | tail -1 | cut -c1-36) | $(grep '^done: best' $f)"; done
