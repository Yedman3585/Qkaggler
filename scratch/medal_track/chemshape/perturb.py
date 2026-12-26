"""Calibration start: add Gaussian noise of size sigma to the unit vectors of a fit, refit weights by ALS, save."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'chem_fit'))
from als import ALS, sign_gauge
z = np.load(sys.argv[1])
U, W = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
sigma, sweeps, out = float(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None
rng = np.random.default_rng(1)
U = U / np.linalg.norm(U, axis=2, keepdims=True)
Up = U + sigma * rng.standard_normal(U.shape) / np.sqrt(U.shape[2])
Up /= np.linalg.norm(Up, axis=2, keepdims=True)
als = ALS()
print(f'sigma {sigma}: noisy vectors, old weights {1e3 * als.error(Up, W):.1f} mHa', flush=True)
Wp = als.sweep(Up, W, sweeps=sweeps, verbose=False)
print(f'  after {sweeps} ALS sweeps {1e3 * als.error(Up, Wp):.1f} mHa', flush=True)
if out:
    Wp = sign_gauge(Wp, iters=300)
    np.savez(out, U=Up, W=Wp)
