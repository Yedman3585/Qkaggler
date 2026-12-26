"""Write a submission npz: the public table's words, tree and shapes, with refit weights.

    python make_npz.py PUBLIC.npz FIT.npz OUT.npz
FIT.npz holds w (R,B,C) and W (R,C) as in tools/chem_alfit.py; the npz stores W := w and H2_I := W + sum_b w.
"""
import sys
import numpy as np

pub, fit, out = sys.argv[1:4]
z = np.load(pub)
f = np.load(fit)
w, W = np.asarray(f['w'], np.float64), np.asarray(f['W'], np.float64)
assert w.shape == z['W'].shape and W.shape == z['H2_I'].shape
arr = {k: z[k] for k in z.files}
arr['W'] = w
arr['H2_I'] = W + w.sum(axis=1)
np.savez(out, **arr)
print('wrote', out, 'max |dw|', float(np.abs(w - z['W']).max()), 'max |dH2_I|', float(np.abs(arr['H2_I'] - z['H2_I']).max()))
