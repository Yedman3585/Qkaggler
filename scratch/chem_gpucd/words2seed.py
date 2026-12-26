"""words + w (lattice checkpoint) -> continuous seed npz (U unit rows (R,B,N), W (R,B,C), theta, edges)."""
import sys
import numpy as np
z = np.load(sys.argv[1]); out = sys.argv[2]
words = z['words'].astype(np.float64); w = z['w']; edges = z['tree_edges']; brot = int(z['brot'])
R, B, C = w.shape; N = edges.shape[0] + 1
th = words / 2 ** (brot - 1)
ang = np.pi * th; v = np.zeros((words.shape[0], N)); v[:, 0] = 1
co, si = np.cos(ang), np.sin(ang)
for k, (p, c) in enumerate(edges):
    pv, cv = v[:, p].copy(), v[:, c].copy()
    v[:, p] = co[:, k] * pv - si[:, k] * cv; v[:, c] = si[:, k] * pv + co[:, k] * cv
np.savez(out, U=v.reshape(R, B, N), W=w, theta=th, edges=edges)
print('saved', out, v.shape)
