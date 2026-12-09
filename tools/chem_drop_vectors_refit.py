"""Keep a submission's b7 words; drop the d weakest vectors of every group (smaller B) and refit w.

Answers: how much accuracy does a smaller group size B cost when the public words are kept?  The
verifier prices the inner state preparation by ceil((B+1)/16) blocks, so B <= 111 saves R*C
Toffolis and shortens the loader table by R*d rows.  Only w is refit (L-BFGS on error_2 alone;
error_1, E_gap and sign structure ignored), so the numbers are optimistic for fixed words.

    python tools/chem_drop_vectors_refit.py verifiers RUN/submission.npz 0,16,32 300 [OUT_PREFIX]
"""
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, sys.argv[1])
from dfthcsos.verify import load_inputs  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402

path = sys.argv[2]
drops = [int(t) for t in sys.argv[3].split(',')]
iters = int(sys.argv[4])
outp = sys.argv[5] if len(sys.argv) > 5 else None

npz = np.load(path)
words, edges = npz['angle_words'], npz['tree_edges']
inp = load_inputs(path)
w0 = inp.w
R, B, C = w0.shape
n = 76
n2 = n * n
u = dm.reconstruct_u_vectors(words / 64, edges)
_, ub = dm.split_u_vectors(u, w0)
T = inp.ref['tei'].reshape(n2, n2).copy()
I = np.eye(n).ravel()
Sf = inp.S.ravel()
T += 0.5 * (np.outer(Sf, I) + np.outer(I, Sf))
norms = np.sqrt((w0 ** 2).sum(2))


def run(d):
    keep = np.sort(np.argsort(-norms, axis=1)[:, :B - d], axis=1)       # (R, B-d) kept indices
    B2 = B - d
    U2 = np.take_along_axis(ub, keep[:, :, None], axis=1)
    P = np.einsum('rbp,rbq->rbpq', U2, U2).reshape(R, B2, n2)
    winit = np.take_along_axis(w0, keep[:, :, None], axis=1)

    def fg(x):
        w = x.reshape(R, B2, C)
        Xf = np.einsum('rbc,rbk->rck', w, P).reshape(R * C, n2)
        D = Xf.T @ Xf
        D -= T
        G = 4.0 * (Xf @ D).reshape(R, C, n2)
        return float(np.sum(D * D)), np.einsum('rck,rbk->rbc', G, P).ravel()

    t = time.time()
    e0 = np.sqrt(fg(winit.ravel())[0])
    res = minimize(fg, winit.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': iters, 'maxcor': 30, 'ftol': 0, 'gtol': 0})
    e1 = np.sqrt(res.fun)
    print(f'B={B2:3d} (drop {d:2d}): error_2 start {1000*e0:9.3f} mHa  after {res.nit} L-BFGS its {1000*e1:8.3f} mHa  '
          f'[{time.time()-t:.0f} s]', flush=True)
    if outp:
        np.savez(f'{outp}_B{B2}.npz', keep=keep, w=res.x.reshape(R, B2, C), error_2=e1)


for d in drops:
    run(d)
