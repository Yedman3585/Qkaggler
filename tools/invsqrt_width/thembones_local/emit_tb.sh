#!/bin/bash
# usage: emit_tb.sh NAME CAP [I39_CAPS]  -> ThemBones' emit (fixed r59b0 angles) at cfg cap CAP; kmx -> kmb; sha
source /mnt/c/Users/user/AppData/Local/Temp/claude/171a464db663013f/c4200997-bfe8-4def-bdba-ef383ad6daed/scratchpad/inv35g/tb_env.sh
NAME=$1; CAP=$2; export I39_CAPS=${3:-}
O=$W/files/$NAME; mkdir -p $O; rm -f $O/invsqrt.kmx $O/invsqrt.kmb
$PJ -I -c "import json,sys; c=json.load(open('$W/cfg_dq18c_local.json')); c['cap']=int(sys.argv[1]); json.dump(c, open('$O/cfg.json','w'))" $CAP
cp $TB/data/r59b0/angles.json $O/angles.json
T0=$(date +%s)
(cd $W && PYTHONPATH=$W/tools $PJ -u $W/tools/r64_inv_stack_xcrun.py emit $W/src $O $O/angles.json $O/cfg.json > $O/emit.log 2>&1)
echo "emit $(( $(date +%s) - T0 )) s"; grep -E "S5LEND: lent|R55 net|^emit |per-tag|fx xc|Traceback|Error|assert" $O/emit.log | sort | uniq | cut -c1-260 | head -12
[ -f $O/invsqrt.kmx ] || { echo "NO KMX"; exit 1; }
$PK -I -c "import sys; sys.path.insert(0, '$KMDIR')
import hashlib, kickmix as km
c = km.Circuit.from_file('$O/invsqrt.kmx', format='kmx'); c.to_file('$O/invsqrt.kmb', format='kmb')
print('kmb sha', hashlib.sha256(open('$O/invsqrt.kmb','rb').read()).hexdigest()[:20], 'qubits', c.num_qubits)"
