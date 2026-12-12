#!/bin/bash
# usage: aff.sh NAME IN.kmb -> ThemBones' exact affine audit (P1 step 1) on all inputs, into ~/inv35/pp/NAME
O=~/inv35/pp/$1; IN=$2; mkdir -p $O; cd $O
T0=$(date +%s)
/usr/bin/time -v ~/venv-jax/bin/python -I ~/inv35/tools/invsqrt_pp_affine.py $IN affine.json > affine.log 2>&1
echo "$1: exit $? in $(( $(date +%s) - T0 )) s"; grep -v "^\s" affine.log | head -3 | cut -c1-250; grep -v "^\s" affine.log | tail -4 | cut -c1-250; grep -E "Maximum resident" affine.log
