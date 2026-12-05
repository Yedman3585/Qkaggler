"""Keep a submission's b7 words AND loaders; refit only the weights w for another (R, B, C).

The two-body rows are taken as a prefix in address order and regrouped as R2 x B2 (the verifier
only simulates addresses < 76 + R*B, so a row prefix needs no circuit change).  The weights are
refit by L-BFGS on error_2 alone; error_1, E_gap and sign structure are ignored, so the result is
optimistic: a shape that misses 20 mHa here is closed for these words.

    python tools/chem_fixed_word_refit.py verifiers RUN/submission.npz 9x127 44,40 300   # fewer copies
    python tools/chem_fixed_word_refit.py verifiers RUN/submission.npz 18x63 46 300      # regroup
"""
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, sys.argv[1])
from dfthcsos.verify import load_inputs  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402

path = sys.argv[2]
R2, B2 = map(int, sys.argv[3].split('x'))
Cs = [int(c) for c in sys.argv[4].split(',')]
iters = int(sys.argv[5])

npz = np.load(path)
words, edges = npz['angle_words'], npz['tree_edges']
inp = load_inputs(path)
w0 = inp.w
R, B, C0 = w0.shape
S = inp.S
n = 76
n2 = n * n
u = dm.reconstruct_u_vectors(words / 64, edges)  # b7 words
_, ub = dm.split_u_vectors(u, w0)
rows = ub.reshape(R * B, n)
assert R2 * B2 <= R * B
P = np.einsum('kp,kq->kpq', rows[:R2 * B2], rows[:R2 * B2]).reshape(R2, B2, n2)
T = inp.ref['tei'].reshape(n2, n2).copy()
I = np.eye(n).ravel()
Sf = S.ravel()
T += 0.5 * (np.outer(Sf, I) + np.outer(I, Sf))  # error_2 = ||sum X (x) X - T||_F


def fg(x, C):
    w = x.reshape(R2, B2, C)
    Xf = np.einsum('rbc,rbk->rck', w, P).reshape(R2 * C, n2)
    D = Xf.T @ Xf
    D -= T
    G = 4.0 * (Xf @ D).reshape(R2, C, n2)
    return float(np.sum(D * D)), np.einsum('rck,rbk->rbc', G, P).ravel()


wflat = w0.reshape(R * B, C0)
for C in Cs:
    t = time.time()
    if (R2, B2) == (R, B):  # same grouping: start from the best rank-C truncation of each group
        winit = np.zeros((R2, B2, C))
        for r in range(R):
            e, V = np.linalg.eigh(w0[r] @ w0[r].T)
            e, V = e[::-1], V[:, ::-1]
            k = min(C, B)
            winit[r, :, :k] = V[:, :k] * np.sqrt(np.clip(e[:k], 0, None))
    else:
        winit = np.zeros((R2, B2, C))
        k = min(C, C0)
        winit[:, :, :k] = wflat[:R2 * B2, :k].reshape(R2, B2, k)
    f0, _ = fg(winit.ravel(), C)
    res = minimize(fg, winit.ravel(), args=(C,), jac=True, method='L-BFGS-B',
                   options={'maxiter': iters, 'maxcor': 30, 'gtol': 1e-14, 'ftol': 1e-16})
    w = res.x.reshape(R2, B2, C)
    Dw = 0.5 * np.sum(np.abs(w).sum(1) ** 2 - w.sum(1) ** 2)
    print(f'{R2}x{B2}x{C}: init {1e3 * np.sqrt(f0):.3f} -> refit {1e3 * np.sqrt(res.fun):.3f} mHa  '
          f'D(w)={Dw:.3f} ({res.nit} it, {time.time() - t:.0f}s)', flush=True)
