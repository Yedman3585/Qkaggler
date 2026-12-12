"""Padded locator and Forney preimage as used by the frontier scan (decoded 11 December).

Lambda_pad = Lambda * x^[K even] * prod_{j < floor((35-K)/2)} q_{TAIL[j]},  TAIL = the CF's last nodes
(gamma 3633, 3854, 4054, 3921, 3552, 3384, ...: the slot order read backwards).  Monic, degree 35.
G = pad * H with H the interpolant of s(X_j) e_j / pad(X_j) at the K error positions (degree < K), so that
G(X_j) = s(X_j) e_j and G vanishes at the padding roots.
"""
import numpy as np
from model import EXP, ORDER, mul, inv
import cfmodel as M

SLOT_NODES = [3169, 3257, 3134, 3302, 3727, 3671, 3792, 3592, 3431, 3519, 3384, 3977, 3552, 3921, 4054, 3854, 3633]
TAIL = SLOT_NODES[::-1]


def pad_poly(K):
    """Per-shot padding polynomial coefficients (S x 36)."""
    S = len(K); out = np.zeros((S, 36), np.int64); out[:, 0] = 1
    for s in range(S):
        p = [1]
        if K[s] % 2 == 0: p = [0] + p
        for j in range((35 - K[s]) // 2):
            g = TAIL[j]; q = [g, 1, 1]; r = [0] * (len(p) + 2)
            for i, a in enumerate(p):
                for k2, b in enumerate(q):
                    r[i + k2] ^= int(mul(np.array([a]), np.array([b]))[0])
            p = r
        out[s, :len(p)] = p
    return out


def peval(C, x):
    acc = np.zeros(C.shape[0], np.int64)
    for k in range(C.shape[1] - 1, -1, -1):
        acc = mul(acc, x) ^ C[:, k]
    return acc


def pad_eval_at(K, Xs):
    """pad(X) for per-shot points Xs (S x n)."""
    out = np.where(np.repeat((K % 2 == 0)[:, None], Xs.shape[1], 1), Xs, 1)
    for j in range(17):
        on = ((35 - K) // 2) > j
        qv = mul(Xs, Xs) ^ Xs ^ TAIL[j]
        out = np.where(on[:, None], mul(out, qv), out)
    return out
