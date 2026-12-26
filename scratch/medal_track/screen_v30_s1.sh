#!/bin/bash
# Medal track, step 1b (25.12): fixscreen on 064a11bf at every top-level moment (stride 1) with 4,096 sampled x.
# The stride-24 run (1,090 x) gave one hit that failed the exact simulator (2,361 wrong phases).  A product that is
# recomputed later lives only a few instructions, so stride 24 can miss the moment where the fix-up is one Z.
# Success: hits that pass invsim on all x.  Stop: no hit, or none that passes -> single-moment fix-up moves closed.
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers:$R/tools:$R/scratch/public_1223
cd $R/scratch/public_1223
echo "start $(date)"
$PY -I isorun.py $P fixscreen.py $HOME/pub1225/atakan_out/unz/invsqrt.kmb --samples 4096 --stride 1 --json $HOME/ds/medal/fix_064a_s1.json
echo "done exit $? $(date)"
