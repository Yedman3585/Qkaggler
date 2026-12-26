"""Eckart-Young floor of error_2 for a given number of terms K = R*C.

error_2 = || sum_k vec(X_k) vec(X_k)^T - T' ||_F with T' = tei + (S(x)I + I(x)S)/2 fixed (verifier shift).
The X_k are symmetric, so only the symmetric pair space (dim N(N+1)/2) matters; with an orthonormal basis
of that space the Frobenius norm is preserved.  Best PSD rank-K approximation: keep the top K positive
eigenvalues; floor^2 = sum(neg eig^2) + sum(pos eig beyond K)^2.
Writes T' eigenvalues and eigenvectors to tprime_eig.npz for later use.
"""
import sys, time
import numpy as np
from dfthcsos.scoreinfra.reference import load_reference, check_fcidump, load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower

t0 = time.time()
ref = load_reference(check_fcidump())
tei = np.asarray(ref["tei"], dtype=np.float64)
N = tei.shape[0]
sh = load_fixed_shifts()
print("fixed shifts keys:", {k: np.shape(v) for k, v in sh.items()} if isinstance(sh, dict) else type(sh))
S = symmetric_from_lower(sh["Hsym_lower"], N).astype(np.float64)
# T'[p,q,s,t] = tei[p,q,s,t] + 0.5*S[p,q]*delta[s,t] + 0.5*delta[p,q]*S[s,t]
Tp = tei.copy()
d = np.arange(N)
Tp[:, :, d, d] += 0.5 * S[:, :, None]
Tp[d, d, :, :] += 0.5 * S[None, :, :]
print(f"loaded in {time.time()-t0:.0f}s; ||tei||_F {np.linalg.norm(tei):.4f}  ||T'||_F {np.linalg.norm(Tp):.4f}")
# orthonormal basis of symmetric pairs: e_pp, (e_pq + e_qp)/sqrt2
iu = np.triu_indices(N)
P = len(iu[0])
wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
M = Tp.reshape(N, N, N, N)[iu[0], iu[1]][:, iu[0], iu[1]]     # (P, P): T'[pq, st] on p<=q, s<=t
M = M * wgt[:, None] * wgt[None, :]
asym = np.linalg.norm(M - M.T)
# check: the symmetric-space norm equals the full norm when T' is pair-symmetric
print(f"pair space dim {P}; ||M||_F {np.linalg.norm(M):.4f} (should equal ||T'||_F if T' is pair-symmetric); asym {asym:.2e}")
M = 0.5 * (M + M.T)
t1 = time.time()
ev, V = np.linalg.eigh(M)
print(f"eigh {time.time()-t1:.0f}s; min eig {ev[0]:.4e}, max eig {ev[-1]:.4f}, #neg {np.sum(ev<0)}")
neg2 = float(np.sum(ev[ev < 0] ** 2))
pos = np.sort(ev[ev > 0])[::-1]
tail = np.concatenate([np.cumsum((pos ** 2)[::-1])[::-1], [0.0]])   # tail[k] = sum_{i>=k} pos_i^2
print(f"negative part floor: {1e3*np.sqrt(neg2):.3f} mHa")
for K in (100, 150, 200, 250, 280, 300, 315, 330, 350, 360, 378, 400, 405, 420, 450, 500, 600, 800):
    print(f"  K = R*C = {K:4d}: error_2 >= {1e3*np.sqrt(neg2 + tail[K]):8.3f} mHa")
np.savez("tprime_eig.npz", ev=ev, V=V.astype(np.float32), iu0=iu[0], iu1=iu[1])
