#!/bin/bash
# usage: kmb.sh DIR -> DIR/invsqrt.kmx -> DIR/invsqrt.kmb, print sha and qubits
source /mnt/c/Users/user/AppData/Local/Temp/claude/171a464db663013f/c4200997-bfe8-4def-bdba-ef383ad6daed/scratchpad/inv35g/tb_env.sh
O=$1
$PK -I -c "import sys; sys.path.insert(0, '$KMDIR')
import hashlib, kickmix as km
c = km.Circuit.from_file('$O/invsqrt.kmx', format='kmx'); c.to_file('$O/invsqrt.kmb', format='kmb')
print('kmb sha', hashlib.sha256(open('$O/invsqrt.kmb','rb').read()).hexdigest()[:20], 'qubits', c.num_qubits)"
