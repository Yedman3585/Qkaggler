#!/bin/bash
# rund16.sh -- quadratic search on the public D16 map from its 70-term formula; success = verified rank <= 69.
SECS=${1:-5000}
cd ~/dqirank && mkdir -p rund16
FLIP_REPORT=600 ./qflip d16/qtarget.txt d16/qstart_70.txt rund16/c01 301 $SECS 20000 8 1000 0 > rund16/c01.log 2>&1 &
FLIP_REPORT=600 ./qflip d16/qtarget.txt d16/qstart_70.txt rund16/c02 302 $SECS 50000 16 3000 0 > rund16/c02.log 2>&1 &
date
wait
date
for f in rund16/*.log; do echo "$f: $(grep 'new best' $f | tail -1 | cut -c1-36) | $(tail -1 $f)"; done
