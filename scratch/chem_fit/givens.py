"""Unit vector <-> Givens-tree angles (the verifier's convention: start at e_0, apply edges in order,
(parent, child) rotation by theta = pi * angle; parents listed before children, root 0)."""
from __future__ import annotations
import numpy as np


def reconstruct(theta_over_pi, edges):
    nv = theta_over_pi.shape[0]
    v = np.zeros((nv, len(edges) + 1)); v[:, 0] = 1.0
    for k, (p, c) in enumerate(edges):
        pv, cv = v[:, p].copy(), v[:, c].copy()
        th = np.pi * theta_over_pi[:, k]
        co, si = np.cos(th), np.sin(th)
        v[:, p] = co * pv - si * cv
        v[:, c] = si * pv + co * cv
    return v


def angles(u, edges):
    """theta/pi (nv, N-1) with reconstruct(angles(u)) == u for unit rows u."""
    N = u.shape[1]
    children = {p: [] for p in range(N)}
    order = {}
    for k, (p, c) in enumerate(edges):
        children[p].append((k, c)); order[c] = k
    # subtree masses, children before parents: process edges in reverse
    S2 = u ** 2
    sub = S2.copy()
    for k in range(len(edges) - 1, -1, -1):
        p, c = edges[k]
        sub[:, p] += sub[:, c]
    S = np.sqrt(sub)
    th = np.zeros((u.shape[0], len(edges)))
    for p in range(N):
        ch = children[p]
        if not ch:
            continue
        a = u[:, p].copy()                                  # remaining amplitude after the last child
        for k, c in reversed(ch):
            alpha = S[:, c] * (np.sign(u[:, c]) + (u[:, c] == 0) if not children[c] else 1.0)
            a_prev = np.sqrt(a ** 2 + alpha ** 2)
            th[:, k] = np.arctan2(alpha, a) / np.pi          # cos = a / a_prev, sin = alpha / a_prev
            a = a_prev
    return th


def mst_tree(Wgt, root=0):
    """Maximum spanning tree on weights Wgt (N x N), edges listed parent-first by Prim from the root."""
    N = Wgt.shape[0]
    intree = np.zeros(N, bool); intree[root] = True
    best = Wgt[root].copy(); par = np.full(N, root)
    edges = []
    for _ in range(N - 1):
        cand = np.where(~intree, best, -np.inf)
        c = int(np.argmax(cand))
        edges.append((int(par[c]), c)); intree[c] = True
        upd = (~intree) & (Wgt[c] > best)
        best[upd] = Wgt[c][upd]; par[upd] = c
    return np.array(edges)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    u = rng.normal(size=(5, 76)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    u[0, 3] = 0.0; u[0] /= np.linalg.norm(u[0])
    K = np.load('../../scratch/chem_fit/K_exchange.npy') if False else rng.random((76, 76))
    K = K + K.T
    for edges in (np.array([(i, i + 1) for i in range(75)]), mst_tree(K)):
        th = angles(u, edges)
        print('roundtrip error', np.abs(reconstruct(th, edges) - u).max())
