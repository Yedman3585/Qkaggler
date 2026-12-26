"""continuous fit (U, W) -> lattice checkpoint (words = nearest b7 rounding on `edges`, w = W) for gcd.py --resume."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chem_fit'))
from givens import angles
f = np.load(sys.argv[1]); edges = np.load(sys.argv[2])['tree_edges']; out = sys.argv[3]
U = f['U']; W = np.asarray(f['W'], np.float64); R, B, C = W.shape
u = (U / np.linalg.norm(U, axis=2, keepdims=True)).reshape(-1, U.shape[2])
words = np.mod(np.rint(angles(u, edges) * 64), 128).astype(np.int32)
np.savez(out, words=words, w=W, tree_edges=edges, brot=7)
print('saved', out, words.shape)
