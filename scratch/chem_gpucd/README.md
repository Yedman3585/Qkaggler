# chem_gpucd: exact b7 lattice descent on the GPU, and diagnostics of the rounding loss (23.12)

The result and the closure are in `experiments/results/2026-12-23-chem-lattice-gpu-rounding-structure-DO-NOT-REPEAT.md`.

| File | What it does |
| --- | --- |
| `gcd.py` | exact coordinate descent on angle words (±1, ±2), all candidates of a row visit scored on the GPU; w refit (optax L-BFGS) after each sweep; f64 check |
| `sens.py` | error_2 when one group at a time is rounded; Coulomb-block spectrum and the rank-C "diagonal group" floor |
| `sens2.py` | splits the rounding loss dH into the pp×pp, pp×pq and pq×pq blocks |
| `stiff.py` | first-order Gauss–Newton sensitivity per angle; how many vectors carry the loss |
| `aug_test.py` | refits w after rounding, with or without 76 exact vectors e_i per group |
| `words2seed.py` | turns a lattice checkpoint (words, w) into a continuous seed (U, W) for `chem_fit/run_fit.py` |
| `roundcheck.py` | nearest-rounding error of a continuous fit |
| `cont2words.py` | continuous fit → lattice checkpoint (nearest words) for `gcd.py --resume` |

Run from WSL with `PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python`:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false $PY gcd.py ../chem_fit/runs/noise_nu0.npz out.npz --resume ../chem_lattice/run2.npz \
    --sweeps 200 --moves 100 --witers 300
```

Checkpoints:

* `g127_a.npz` — 64.873 mHa on the lattice after 3 sweeps;
* `relax_g127a.npz` — its continuous relaxation, 16.507 mHa.
