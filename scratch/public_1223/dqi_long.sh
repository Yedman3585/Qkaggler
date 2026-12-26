#!/bin/bash
# Failure rate of M15 a245d193 vs d856de9b on 3,072,000 more shots each (seed 202), dqisim.
cd ~/ds
for c in a245 d856; do
  echo "== $c start $(date)"
  ./dqisim run dqi_$c.ops tables.bin 3072000 202 --threads 14 --fails fails_${c}_s202.txt
  echo "== $c done $(date)"
done
