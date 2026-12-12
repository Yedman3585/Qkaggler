#!/bin/bash
# usage: sweep.sh CAP... -> for each cap: emit (fixed angles) -> kmb -> official verifier, 1 shot per input
D=/mnt/c/Users/user/AppData/Local/Temp/claude/171a464db663013f/c4200997-bfe8-4def-bdba-ef383ad6daed/scratchpad/inv35g
for CAP in "$@"; do
  echo "=== cap $CAP $(date +%H:%M:%S)"
  bash $D/emit_tb.sh cap$CAP $CAP 2>&1 | grep -E "^emit [0-9]|FC17 r24|Traceback|Error|assert|NO KMX|kmb sha" | sort | uniq | cut -c1-220
  [ -f ~/inv35/files/cap$CAP/invsqrt.kmb ] && bash $D/verify1.sh ~/inv35/files/cap$CAP 1 2044 | grep -E "verify exit|score|toffoli_count|toffoli_equivalent|rotation_count|num_qubits|worst_error|Error|rror:" | cut -c1-200
done
