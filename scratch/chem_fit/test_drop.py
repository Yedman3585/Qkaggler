import numpy as np, sys
sys.argv = ['x', 'runs/fit_rr_eig_a.npz', '/dev/null', '--B', '127']
src = open('shrink.py').read()
src = src[:src.index("R, B0, C0 = W.shape")]
import jax
exec(src)
sc = drop_scores(U, W)
u = U / np.linalg.norm(U, axis=2, keepdims=True)
for (r, b) in [(0, 0), (3, 77), (8, 126)]:
    W2 = W.copy(); W2[r, b] = 0
    e0 = prob.exact(U, W)[0]; e1 = prob.exact(U, W2)[0]
    print(r, b, 'brute', e1**2 - e0**2, 'formula', sc[r, b])
