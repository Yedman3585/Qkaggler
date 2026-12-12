#!/bin/bash
# usage: verify1.sh DIR [SHOTS_PER_X=1] [BATCH=2044] -> official invsqrt verifier on DIR/invsqrt.kmb
source /mnt/c/Users/user/AppData/Local/Temp/claude/171a464db663013f/c4200997-bfe8-4def-bdba-ef383ad6daed/scratchpad/inv35g/tb_env.sh
O=$1; SPX=${2:-1}; BS=${3:-2044}
cd /mnt/c/Users/user/Downloads/google-verifiable-quantum-circuit-compilation/verifiers
T0=$(date +%s)
PYTHONPATH=$KMDIR $PK -u invsqrt/verify_submission_invsqrt.py $O/invsqrt.kmb --shots-per-x $SPX --batch-size $BS > $O/verify_spx$SPX.log 2>&1
echo "verify exit $? in $(( $(date +%s) - T0 )) s"; tail -15 $O/verify_spx$SPX.log | cut -c1-250
