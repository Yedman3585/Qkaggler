"""How a Givens tree (tree_edges) treats the 7-bit rounding of a continuous DF-THC structure.

For every tree it prints
  * the expected error_2 of uniform random rounding (Gauss-Newton, w fixed), split into the isotropic part
    4 ||j_t||^2 s_b and the directional part 8 (j_t . g_b)^2, where j_t = du/dtheta_t, s_b = sum_cc' w_bc w_bc'
    <X_c, X_c'>, g_b = A_b u_b off u_b, A_b = sum_c w_bc X_c (per vector b of group r);
  * the mean squared grid offset of the angles (1/12 = 0.0833 if uniform), plain and weighted by the isotropic
    curvature, and for the stiffest 10% of the angles.
A curvature-weighted offset well below 1/12 means the stiff angles sit near grid points: the structure remembers
a lattice it was relaxed from (experiments/results/2026-12-10-chem-own-quantization-pipeline-DO-NOT-REPEAT.md:
0.053 in the public tree for runs/public_b, 0.074-0.079 in other trees, and the expected random-rounding error
is 337 mHa in all of them).  With --huffman it also writes the tree minimizing sum_t mass_t (the isotropic
proxy: a Huffman tree on the orbital masses sum_b (sum_c w_bc^2) u_bj^2, orbital 0 surviving every merge).

    python tools/chemquant/tree_proxy.py STRUCTURE.npz TREE [TREE ...] [--huffman OUT.npz]

STRUCTURE.npz holds U (R, B, N) and W (R, B, C); TREE is an npz with tree_edges or the word log-depth.
Only numpy is needed.
"""
from __future__ import annotations

import argparse
import heapq

import numpy as np

BROT = 7


def log_depth_tree(n: int) -> np.ndarray:
    """optimizer/encode.log_depth_tree, without its imports."""
    edges, level, depth = [], [0], 0
    while len(edges) < n - 1:
        nxt = []
        for label in level:
            nxt.append(label)
            right = label + (1 << depth)
            if right < n:
                edges.append((label, right))
                nxt.append(right)
        level, depth = nxt, depth + 1
    return np.asarray(edges, dtype=np.int64)


def angles(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """theta (radians) of every edge such that the tree maps e_0 to each row of u (encode.tree_angles * pi)."""
    v = u / np.linalg.norm(u, axis=1, keepdims=True)
    v = v.copy()
    th = np.zeros((len(v), len(edges)))
    for t in range(len(edges) - 1, -1, -1):
        p, q = edges[t]
        th[:, t] = np.arctan2(v[:, q], v[:, p])
        v[:, p] = np.hypot(v[:, p], v[:, q])
        v[:, q] = 0.0
    return th


def tangents(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """j_t = du/dtheta_t for every edge t: (n, T, N), by forward decoding with derivative propagation."""
    n, N = u.shape
    th = angles(u, edges)
    c, s = np.cos(th), np.sin(th)
    x = np.zeros((n, N))
    x[:, 0] = 1.0
    J = np.zeros((n, len(edges), N))
    for t, (p, q) in enumerate(edges):
        xp, xq = x[:, p].copy(), x[:, q].copy()
        J[:, t, p] = -s[:, t] * xp - c[:, t] * xq
        J[:, t, q] = c[:, t] * xp - s[:, t] * xq
        Jp, Jq = J[:, :t, p].copy(), J[:, :t, q].copy()
        J[:, :t, p] = c[:, t, None] * Jp - s[:, t, None] * Jq
        J[:, :t, q] = s[:, t, None] * Jp + c[:, t, None] * Jq
        x[:, p] = c[:, t] * xp - s[:, t] * xq
        x[:, q] = s[:, t] * xp + c[:, t] * xq
    unit = u / np.linalg.norm(u, axis=1, keepdims=True)
    assert np.allclose(np.abs(np.sum(x * unit, axis=1)), 1.0, atol=1e-8), 'tree does not reproduce the vectors'
    return J


def huffman(M: np.ndarray) -> np.ndarray:
    """Forward edges of the Huffman merge tree on orbital masses M; orbital 0 survives every merge it is in."""
    heap = [(float(m), j, j) for j, m in enumerate(M)]
    heapq.heapify(heap)
    merges, k = [], len(M)
    while len(heap) > 1:
        ma, _, a = heapq.heappop(heap)
        mb, _, b = heapq.heappop(heap)
        if b == 0:
            a, b = b, a
        merges.append((a, b))
        heapq.heappush(heap, (ma + mb, k, a))
        k += 1
    return np.asarray(merges[::-1], dtype=np.int64)


def report(U: np.ndarray, W: np.ndarray, edges: np.ndarray) -> dict:
    R, B, N = U.shape
    var = (np.pi / (1 << (BROT - 1))) ** 2 / 12          # uniform rounding of a 7-bit angle (theta/pi = k/64)
    iso = dirn = 0.0
    curv, offs = [], []
    for r in range(R):
        u = U[r] / np.linalg.norm(U[r], axis=1, keepdims=True)
        w = W[r]
        K1 = u @ u.T
        s = np.einsum('bc,cd,bd->b', w, w.T @ (K1 ** 2) @ w, w)   # sum_cc' w_bc w_bc' <X_c, X_c'>
        g = ((w @ w.T) * K1) @ u                                    # A_b u_b
        g -= np.sum(g * u, axis=1, keepdims=True) * u
        J = tangents(u, edges)
        c = s[:, None] * np.sum(J ** 2, axis=2)                     # isotropic curvature per angle (B, T)
        iso += 4 * np.sum(c)
        dirn += 8 * np.sum(np.einsum('btn,bn->bt', J, g) ** 2)
        k = angles(u, edges) / np.pi * (1 << (BROT - 1))
        curv.append(c.ravel())
        offs.append((k - np.round(k)).ravel())
    c, off = np.concatenate(curv), np.concatenate(offs)
    top = c >= np.quantile(c, 0.9)
    return {'expected_mHa': 1e3 * np.sqrt(var * (iso + dirn)), 'isotropic': var * iso, 'directional': var * dirn,
            'off2': float(np.mean(off ** 2)), 'off2_weighted': float(np.sum(c * off ** 2) / c.sum()),
            'off2_stiff10': float(np.mean(off[top] ** 2))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('structure')
    ap.add_argument('trees', nargs='+', help='npz files with tree_edges, or log-depth')
    ap.add_argument('--huffman', help='write the Huffman tree on the w^2-weighted orbital masses here')
    a = ap.parse_args()
    z = np.load(a.structure)
    U, W = np.asarray(z['U'], np.float64), np.asarray(z['W'], np.float64)
    N = U.shape[2]
    for name in a.trees:
        edges = log_depth_tree(N) if name == 'log-depth' else np.load(name)['tree_edges'].astype(np.int64)
        m = report(U, W, edges)
        print(f'{name}: expected random-rounding error_2 {m["expected_mHa"]:6.1f} mHa (isotropic {m["isotropic"]:.5f}, '
              f'directional {m["directional"]:.5f}); offset^2 {m["off2"]:.4f}, curvature-weighted '
              f'{m["off2_weighted"]:.4f}, stiffest 10% {m["off2_stiff10"]:.4f} (uniform 0.0833)', flush=True)
    if a.huffman:
        Uf = U.reshape(-1, N)
        un = Uf / np.linalg.norm(Uf, axis=1, keepdims=True)
        wt = np.sum(W ** 2, axis=2).reshape(-1)
        np.savez(a.huffman, tree_edges=huffman(np.sum(wt[:, None] * un ** 2, axis=0)))
        print('wrote', a.huffman)


if __name__ == '__main__':
    main()
