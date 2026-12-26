#!/bin/bash
# Medal track, step 1 (25.12): the two automated micro-screens of 23.12 (run then on f242c802) on the current public
# invsqrt 064a11bf (V30).  Success: fix-up families worth >= 1 Toffoli-eq that become CZ-only at a later moment, or a
# duplicate product whose keep-alive gap stays <= 35 live wires.  Stop: neither -> automated micro-edits on V30 closed.
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
P=$R/kickmix:$R/verifiers:$R/tools:$R/scratch/public_1223
C=$HOME/pub1225/atakan_out/unz/invsqrt.kmb
O=$HOME/ds/medal
mkdir -p $O
cd $R/scratch/public_1223
echo "start $(date)"
( $PY -I isorun.py $P fixscreen.py $C --json $O/fix_064a.json > $O/fix_064a.log 2>&1; echo "fixscreen exit $? $(date)" >> $O/fix_064a.log ) &
( $PY -I isorun.py $P dupreuse.py $C > $O/dup_064a.log 2>&1; echo "dupreuse exit $? $(date)" >> $O/dup_064a.log ) &
wait
echo "done $(date)"
