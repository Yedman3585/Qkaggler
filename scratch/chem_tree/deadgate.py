"""deadgate.py (26.12, scratch/chem_tree): paper gate for a Givens tree adapted to localized vectors.

For every two-body vector u (rows 76.. of the table) and a rooted spanning tree with edges in parent-first order,
the edge (p, c) must move the weight W_c = sum of u_i^2 over subtree(c) out of the amplitude a_p left at p.
At brot bits the angle step is pi / 2^(brot-1); an edge with W_c / a_p^2 < sin^2(pi / 2^brot) rounds to "no
movement" (word 0 or 2^(brot-1)), and then every edge inside subtree(c) is dead (its word cannot change u).
Counts per tree: live words (must be loaded exactly), zero words at subtree boundaries, dead words, and the weight
dropped by the zero roundings (a proxy for the extra error).  Read-only.

    python deadgate.py MODEL.npz SUBMISSION.npz [--brot 7]
"""
from __future__ import annotations
import sys
import numpy as np

model, sub = sys.argv[1], sys.argv[2]
brot = int(sys.argv[sys.argv.index('--brot') + 1]) if '--brot' in sys.argv else 7
u = np.load(model)['u'].reshape(-1, 76)
u = u / np.linalg.norm(u, axis=1, keepdims=True)
s = np.load(sub)
pub_edges = [tuple(map(int, e)) for e in s['tree_edges']]
thr = np.sin(np.pi / 2 ** brot) ** 2


def stats(edges, u, thr):
    children = {i: [] for i in range(76)}
    for p, c in edges: children[p].append(c)
    order = edges
    # subtree membership
    sub = {}
    def collect(c):
        out = [c]
        for d in children[c]: out += collect(d)
        sub[c] = out; return out
    collect(0)
    sub_idx = {c: np.array(v) for c, v in sub.items()}
    n = len(u); live = zero = dead = 0; dropped = np.zeros(n)
    for a in range(n):
        w = u[a] ** 2
        amp = np.zeros(76); amp[0] = 1.0           # weight available at each node (squared amplitude)
        isdead = np.zeros(76, bool)
        for p, c in order:
            if isdead[p] or amp[p] <= 1e-300:
                dead += 1; isdead[c] = True; continue
            Wc = w[sub_idx[c]].sum()
            if Wc / amp[p] < thr:
                zero += 1; isdead[c] = True; dropped[a] += Wc; continue
            live += 1
            amp[c] = Wc; amp[p] -= Wc
    tot = n * len(order)
    return live / tot, zero / tot, dead / tot, dropped


def depth_profile(edges):
    par = {c: p for p, c in edges}; d = []
    for c in par:
        k, x = 0, c
        while x != 0: x = par[x]; k += 1
        d.append(k)
    return max(d), np.mean(d), sum(1 for p, c in edges if p == 0)


def mst_tree(u, root=0):
    # maximum spanning tree on co-occurrence weights, then BFS order from the root (parents first)
    A = np.abs(u)
    C = A.T @ A; np.fill_diagonal(C, 0)
    inT = np.zeros(76, bool); inT[root] = True; best = C[root].copy(); bp = np.full(76, root)
    edges = []
    for _ in range(75):
        cand = np.where(~inT)[0]; j = cand[np.argmax(best[cand])]
        edges.append((int(bp[j]), int(j))); inT[j] = True
        upd = (~inT) & (C[j] > best); best[upd] = C[j][upd]; bp[upd] = j
    # parent-first BFS order
    children = {i: [] for i in range(76)}
    for p, c in edges: children[p].append(c)
    out, q = [], [root]
    while q:
        x = q.pop(0)
        for c in sorted(children[x], key=lambda c: -C[x, c]): out.append((x, c)); q.append(c)
    return out


def star_tree(u, root=0):
    wt = (u ** 2).sum(0)
    others = [i for i in np.argsort(-wt) if i != root]
    return [(root, int(i)) for i in others]


for name, edges in [('public', pub_edges), ('MST co-occurrence', mst_tree(u)), ('star (heavy first)', star_tree(u))]:
    mx, mean, deg0 = depth_profile(edges)
    lv, zr, dd, dropped = stats(edges, u, thr)
    print(f'{name:22s} depth max {mx:2d} mean {mean:5.1f} root degree {deg0:2d} | live {lv:.3f} zero {zr:.3f} dead {dd:.3f} | '
          f'dropped weight median {np.median(dropped):.2e} p90 {np.percentile(dropped, 90):.2e} max {dropped.max():.2e}')
