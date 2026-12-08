"""Fast exact chemistry metrics at fixed angle words, for refitting the weights w (R,B,C) and W (R,C).

With the words fixed, every two-body row u_i is fixed, and X_k = sum_b w_bk P_b with P_b = u_b u_b^T.  So
    error_2^2 = sum_kl <X_k, X_l>^2 - 2 sum_k <X_k (x) X_k, T> + ||T||^2,   T = tei + (S (x) I + I (x) S)/2
reduces to 127x127 blocks: G[i,j] = (u_i . u_j)^2 and Tm[i,j] = <P_i (x) P_j, T> for rows in the same group.
error_1, Lambda, E_gap and lambda_eff follow verifiers/dfthcsos/scoreinfra/dfthc_math.py exactly.

    PYTHONPATH=kickmix:verifiers python tools/chem_wfit.py check submission.npz
    PYTHONPATH=kickmix:verifiers python tools/chem_wfit.py dump submission.npz model.npz   (arrays for tools/chem_alfit.py)
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


class Model:
    def __init__(self, npz_path: str):
        from dfthcsos.verify import load_inputs
        from dfthcsos.scoreinfra import dfthc_math as dm
        z = np.load(npz_path)
        self.inp = inp = load_inputs(npz_path)
        self.words = z['angle_words']; self.edges = z['tree_edges']
        brot = 7
        u_all = dm.reconstruct_u_vectors(self.words / (1 << (brot - 1)), self.edges)
        u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
        N = inp.ref['oei'].shape[0]
        self.N = N
        R, B, C = inp.w.shape
        self.R, self.B = R, B
        self.v1 = u_all[:N]                                   # one-body rows
        self.u = u_all[N:].reshape(R, B, N)                    # two-body rows
        ref = inp.ref
        self.h1_thc = ref['oei'] - 0.5 * np.einsum('prrq->pq', ref['tei'])
        S = inp.S; eta = ref['electrons']
        self.h1_base = self.h1_thc - 0.5 * eta * S + inp.beta_1 * np.eye(N)
        self.ecore, self.eta, self.beta_1, self.E_upper = ref['ecore'], eta, inp.beta_1, inp.energy_upper
        U = self.u.reshape(R * B, N)
        dots = U @ U.T
        self.G = (dots ** 2).reshape(R, B, R, B).transpose(0, 2, 1, 3).copy()   # G[r, r', b, b']
        # T as an N^2 x N^2 matrix applied to vec(P_i)
        T = ref['tei'].reshape(N * N, N * N).astype(np.float64).copy()
        I = np.eye(N).ravel()
        Sv = S.ravel()
        T += 0.5 * (np.outer(Sv, I) + np.outer(I, Sv))
        Pv = np.einsum('ip,iq->ipq', U, U).reshape(R * B, N * N)
        TP = Pv @ T                                            # (RB, N^2)
        self.Tm = np.stack([TP[r * B:(r + 1) * B] @ Pv[r * B:(r + 1) * B].T for r in range(R)])   # (R, B, B)
        self.T2 = float(np.sum(T * T))
        del T, TP

    # ---- error_2 -------------------------------------------------------------------
    def err2_sq(self, w):
        """w: (R, B, C).  Returns error_2^2 and its gradient."""
        R = self.R
        S = np.einsum('rab,rac,sbd->rscd', self.G, w, w, optimize=True) if False else None
        # S[r,s] = w_r^T G[r,s] w_s   (C x C)
        GW = np.einsum('rsab,sbd->rsad', self.G, w, optimize=True)          # (R,R,B,C)
        Sm = np.einsum('rac,rsad->rscd', w, GW, optimize=True)              # (R,R,C,C)
        a2 = float(np.sum(Sm * Sm))
        Tw = np.einsum('rab,rbc->rac', self.Tm, w, optimize=True)
        at = float(np.sum(w * Tw))
        val = a2 - 2 * at + self.T2
        grad = 4 * np.einsum('rsad,rscd->rac', GW, Sm, optimize=True) - 4 * Tw
        return val, grad

    # ---- one-body part ------------------------------------------------------------------
    def h1_prime(self, w, W):
        alpha = np.einsum('rc,rbc->rb', W, w)                                # weight of P_rb in sum W X
        U = self.u.reshape(-1, self.N)
        return self.h1_base - (U * alpha.reshape(-1)[:, None]).T @ U

    def metrics(self, w, W):
        h1p = self.h1_prime(w, W)
        ev, evec = np.linalg.eigh(h1p)
        ov = np.abs(self.v1 @ evec)
        qi, ii = linear_sum_assignment(-ov)
        lam = np.empty_like(ev); lam[qi] = ev[ii]
        h1q = np.einsum('j,jp,jq->pq', lam, self.v1, self.v1)
        e1 = float(np.linalg.norm(h1q - h1p))
        e2sq, _ = self.err2_sq(w)
        lam_h1 = float(np.sum(np.abs(ev)))
        wB = W + w.sum(1)
        lam_h2 = float(0.25 * np.sum((np.abs(w).sum(1) + np.abs(wB)) ** 2))
        Lam = lam_h1 + lam_h2
        E_SOS = self.ecore - self.eta * self.beta_1 - (lam_h1 - float(np.sum(ev))) - 0.5 * float(np.sum(W ** 2))
        E_gap = self.E_upper - E_SOS
        le = float(np.sqrt(E_gap * (2 * Lam - E_gap))) if 0 < E_gap <= 2 * Lam else float('nan')
        return dict(error_1=e1, error_2=float(np.sqrt(max(e2sq, 0))), Lambda=Lam, E_gap=E_gap, lambda_eff=le)


def main():
    if sys.argv[1] == 'dump':
        m = Model(sys.argv[2])
        np.savez(sys.argv[3], G=m.G, Tm=m.Tm, T2=m.T2, u=m.u, v1=m.v1, h1_base=m.h1_base, w=m.inp.w, W=m.inp.W,
                 consts=np.array([m.ecore, m.eta, m.beta_1, m.E_upper]))
        print('wrote', sys.argv[3])
        return
    if sys.argv[1] == 'check':
        import time
        t = time.time(); m = Model(sys.argv[2]); print(f'model built in {time.time() - t:.1f}s')
        t = time.time(); print('fast  ', m.metrics(m.inp.w, m.inp.W), f'{time.time() - t:.2f}s')
        from dfthcsos.verify import evaluate_words
        t = time.time(); r = evaluate_words(m.inp, m.words, m.edges, 7)
        print('official', {k: r[k] for k in ('error_1', 'error_2', 'Lambda', 'E_gap', 'lambda_eff')}, f'{time.time() - t:.1f}s')


if __name__ == '__main__':
    main()
