"""Fraction of Givens angles that a 7-bit word would make exactly trivial (0 or +-pi/2), per tree."""
import sys, numpy as np
from givens import angles, mst_tree
z = np.load(sys.argv[1]); U = z['U'].reshape(-1, 76)
U = U / np.linalg.norm(U, axis=1, keepdims=True)
K = np.load('K_exchange.npy'); J = np.load('J_coulomb.npy')
co = np.abs(U).T @ np.abs(U)                      # orbital co-occurrence in the vectors
chain = np.array([[k, k + 1] for k in range(75)])
for name, edges in [('chain', chain), ('mst-K', mst_tree(K)), ('mst-cooc', mst_tree(co))]:
    th = np.asarray(angles(U, edges))                # theta/pi, (n, 75)
    half = 1 / 128                                    # half a 7-bit step in units of pi
    zero = np.mean(np.abs(th) < half); quarter = np.mean(np.abs(np.abs(th) - 0.5) < half)
    print(f'{name:9s} angles ~0: {zero:.3f}   ~pi/2: {quarter:.3f}   trivial total {zero+quarter:.3f}')
