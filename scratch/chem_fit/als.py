"""Exact per-group weight solve (block coordinate descent) for fixed vectors u.

For group r with pair features Phi_r (B,P) and residual target T_r = T' - sum_{s!=r} A_s^T A_s,
min_{M_r PSD, rank<=C} || Phi_r^T M_r Phi_r - T_r ||_F has the closed form
  K = Phi Phi^T,  G = Phi T_r Phi^T,  Y = K^{-1/2} G K^{-1/2}  -> keep the top C positive eigenpairs,
  w_r = K^{-1/2} V_C diag(sqrt(l_C))  (any C x C rotation of it gives the same error).
float64 numpy throughout.  Used as an outer step between gradient phases.
"""
from __future__ import annotations
import numpy as np
from target import load


class ALS:
    def __init__(self):
        z = load()
        self.T = z['Tw']; self.i = z['i']; self.j = z['j']; self.sm = z['sm']

    def phi(self, U):
        u = U / np.linalg.norm(U, axis=2, keepdims=True)
        return u[:, :, self.i] * u[:, :, self.j] * self.sm          # (R,B,P)

    def error(self, U, W):
        Ph = self.phi(U)
        A = np.einsum('rbc,rbp->rcp', W, Ph).reshape(-1, Ph.shape[-1])
        H = A.T @ A - self.T
        return float(np.sqrt(np.sum(H * H)))

    def sweep(self, U, W, sweeps=3, ridge=1e-10, verbose=False):
        Ph = self.phi(U)
        R, B, P = Ph.shape
        C = W.shape[2]
        PT = np.einsum('rbp,pq->rbq', Ph, self.T)                 # (R,B,P)  Phi_r T
        G0 = np.einsum('rbq,rdq->rbd', PT, Ph)                    # Phi_r T Phi_r^T
        Kx = np.einsum('rbp,sdp->rbsd', Ph, Ph)                   # cross Grams (R,B,R,B)
        W = W.copy()
        for sw in range(sweeps):
            for r in range(R):
                # Phi_r A_s^T = Kx[r,:,s,:] @ W_s   (B,C)
                G = G0[r].copy()
                for s in range(R):
                    if s == r:
                        continue
                    F = Kx[r, :, s, :] @ W[s]
                    G -= F @ F.T
                K = Kx[r, :, r, :] + ridge * np.eye(B)
                ev, EV = np.linalg.eigh(K)
                ev = np.clip(ev, ridge, None)
                Kmh = (EV / np.sqrt(ev)) @ EV.T
                Y = Kmh @ G @ Kmh
                l, V = np.linalg.eigh(0.5 * (Y + Y.T))
                o = np.argsort(l)[::-1][:C]
                l = np.clip(l[o], 0, None)
                W[r] = Kmh @ (V[:, o] * np.sqrt(l))
            if verbose:
                print('  als sweep', sw, 'error_2 mHa', 1e3 * self.error(U, W), flush=True)
        return W


def sign_gauge(W, iters=200, lr=0.05, seed=0):
    """Rotate each group's copies (W_r -> W_r O) to lower D(w); returns rotated W."""
    from scipy.linalg import expm
    W = W.copy()
    for r in range(W.shape[0]):
        Wr = W[r]
        def D(Wm):
            return 0.5 * np.sum(np.sum(np.abs(Wm), 0) ** 2 - np.sum(Wm, 0) ** 2)
        best = D(Wr)
        # flip signs first (free), then greedy Givens rotations between copy pairs
        Wr = Wr * np.sign(np.sum(Wr, 0) + 1e-30)
        C = Wr.shape[1]
        rng = np.random.default_rng(seed)
        cur = D(Wr)
        for it in range(iters):
            a, b = rng.choice(C, 2, replace=False)
            bestang, bestval = 0.0, cur
            for ang in np.linspace(-np.pi / 2, np.pi / 2, 37)[1:-1]:
                c, s = np.cos(ang), np.sin(ang)
                Wt = Wr.copy()
                Wt[:, a] = c * Wr[:, a] - s * Wr[:, b]
                Wt[:, b] = s * Wr[:, a] + c * Wr[:, b]
                Wt[:, [a, b]] *= np.sign(np.sum(Wt[:, [a, b]], 0) + 1e-30)
                v = D(Wt)
                if v < bestval - 1e-12:
                    bestang, bestval, bestW = ang, v, Wt
            if bestang != 0.0:
                Wr, cur = bestW, bestval
        W[r] = Wr
    return W


if __name__ == '__main__':
    import sys, time
    z = np.load(sys.argv[1]); U, W = z['U'], z['W']
    als = ALS()
    t = time.time()
    print('start', 1e3 * als.error(U, W))
    W2 = als.sweep(U, W, sweeps=int(sys.argv[3]) if len(sys.argv) > 3 else 3, verbose=True)
    print('time', time.time() - t)
    np.savez(sys.argv[2], U=U, W=W2)
