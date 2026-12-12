#!/bin/bash
# runkl.sh -- one-by-two product K x K^2 (k u0, k u1) from the naive 84 (7 GF(8) points x 12): bilinear (flip) and
# quadratic (qflip) searches; the public fuses a related map at 70.
SECS=${1:-4500}
cd ~/dqirank && mkdir -p runkl
FLIP_REPORT=600 FLIP_KICK=8 FLIP_KFLIPS=300 ./flip kl/tensor.txt kl/start_tower.txt runkl/k01 401 $SECS 20000 2 0 > runkl/k01.log 2>&1 &
FLIP_REPORT=600 ./qflip qkl/qtarget.txt qkl/qstart_start_tower.txt runkl/q02 402 $SECS 20000 8 1000 0 > runkl/q02.log 2>&1 &
date
wait
date
for f in runkl/*.log; do echo "$f: $(grep 'new best' $f | tail -1 | cut -c1-36) | $(tail -1 $f)"; done
