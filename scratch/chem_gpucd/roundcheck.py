"""Nearest b7 rounding of a continuous fit (U,W) on given edges: error_2 before/after; angle distance to a lattice ref."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chem_fit'))
from target import load
from givens import angles, reconstruct
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']; P = T.shape[0]
f = np.load(sys.argv[1]); U = f['U']; W = np.asarray(f['W'], np.float64)
ref = np.load(sys.argv[2]); edges = ref['tree_edges']; wref = ref['words']
R, B, C = W.shape
u = (U / np.linalg.norm(U, axis=2, keepdims=True)).reshape(-1, 76)
th = angles(u, edges)
ov = np.abs(np.sum(reconstruct(th, edges) * u, axis=1)); print("roundtrip min |overlap|", ov.min())
def err(uu):
    ph = (uu[:, ii] * uu[:, jj] * sm).reshape(R, B, P)
    A = np.einsum('rbc,rbp->rcp', W, ph).reshape(-1, P)
    return 1e3 * np.linalg.norm(A.T @ A - T)
q = np.rint(th * 64)
print(f'continuous {err(u):.3f}  nearest-rounded {err(reconstruct(q / 64, edges)):.3f}')
d = (th * 64 - wref + 64) % 128 - 64
print(f'angle offset from the lattice ref (steps): rms {np.sqrt(np.mean(d**2)):.3f}  |d|>0.5: {np.mean(np.abs(d)>0.5):.3f}  |d|>1.5: {np.mean(np.abs(d)>1.5):.3f}')
print(f'nearest rounding equals the ref word: {np.mean(((q - wref) % 128) == 0):.3f}')
