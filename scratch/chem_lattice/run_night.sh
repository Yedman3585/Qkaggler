#!/usr/bin/env bash
# Overnight lattice coordinate descent for chemistry (clean slate, own fit). Run in WSL:
#   bash run_night.sh            # three independent runs, 4 BLAS threads each (12 of 16 threads)
# Success: error_2 <= 20 mHa with every angle on the brot-7 grid.  Stop: a sweep gains < 2%.
set -euo pipefail
R=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
cd "$R/scratch/chem_lattice"
START=../chem_fit/runs/noise_nu0.npz
RES=${RES:-run2.npz}                       # latest checkpoint from the session
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for cfg in "30 0" "60 1" "15 2"; do
  set -- $cfg
  nohup "$PY" cd.py "$START" night_m$1_s$2.npz --resume "$RES" --sweeps 40 --moves $1 --seed $2 \
        --check 300 --witers 150 > night_m$1_s$2.log 2>&1 &
done
echo "started; progress: tail -f $R/scratch/chem_lattice/night_*.log"
