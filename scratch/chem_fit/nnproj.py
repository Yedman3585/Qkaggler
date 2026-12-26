"""Project a signed fit onto nonnegative copies: per copy keep the dominant sign (X (x) X is sign-blind), clip the rest."""
import sys, numpy as np
from als import ALS
z = np.load(sys.argv[1]); U, W = z['U'], z['W']
s = np.sign(np.sum(W, axis=1, keepdims=True)); s[s == 0] = 1
Wp = np.clip(W * s, 0, None)
als = ALS()
print('signed', 1e3 * als.error(U, W), ' projected', 1e3 * als.error(U, Wp),
      ' clipped mass share', float(np.sum(np.abs(W * s - Wp)) / np.sum(np.abs(W))))
np.savez(sys.argv[2], U=U, W=Wp, V=np.sqrt(Wp))
