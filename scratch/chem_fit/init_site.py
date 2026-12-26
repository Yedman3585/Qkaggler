"""Site-local variant of init_local.py: candidates are eigenvectors of the leaves restricted to one site
or to a pair of sites (plus unit and bond vectors), so every seed vector lives on one or two sites.

Physically local seed: one group per metal centre (d-shell + exchange-bonded ligand orbitals) + global groups.

Metal d-shells are found from the target: orbitals with large on-site Coulomb J_pp and a 5-clique of strong
exchange K_pq = (pq|pq).  Ligand orbitals attach to every metal whose summed exchange to them is >= `share` of
their strongest metal.  Groups are fitted sequentially on the residual: a local group takes the top leaves of
the residual restricted to pairs inside its orbital set, its bases come from OMP over local candidates;
the global group(s) take the top leaves of the full residual.

    python init_local.py R B C OUT.npz [--share 0.5] [--order local-first|global-first]
"""
from __future__ import annotations
import argparse, time
import numpy as np
from target import load
from init import omp, unpack
from fitlib import SITES

ap = argparse.ArgumentParser()
ap.add_argument('R', type=int); ap.add_argument('B', type=int); ap.add_argument('C', type=int)
ap.add_argument('out')
ap.add_argument("--share", type=float, default=0.5)
ap.add_argument("--extra", type=int, default=0, help="also add the top-k non-shell orbitals by exchange")
ap.add_argument('--order', default='local-first')
ap.add_argument("--metals", default="auto")
ap.add_argument("--per-metal", type=int, default=1)
ap.add_argument("--bridges", action="store_true")
ap.add_argument("--neighbors", type=int, default=0)
ap.add_argument("--central", type=int, default=0)
ap.add_argument("--no-global", action="store_true")
ap.add_argument("--per-site", type=int, default=3)
ap.add_argument("--pairs-per-leaf", type=int, default=12)
a = ap.parse_args()
N = 76
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']
K = np.load('K_exchange.npy'); J = np.load('J_coulomb.npy')

# metal shells: greedy 5-cliques among orbitals with J_pp > 0.6 (Fe) plus the Mo-like block
hi = [p for p in range(N) if J[p, p] > 0.6]
left = set(hi); shells = []
while left:
    p = min(left)
    nb = sorted(left - {p}, key=lambda q: -K[p, q])[:4]
    sh = sorted([p] + [q for q in nb if K[p, q] > 0.015])
    shells.append(sh); left -= set(sh)
shells = [s for s in shells if len(s) == 5]
# Mo-like: the 5 mutually exchange-coupled orbitals not in any Fe shell with the largest internal exchange
rest = [p for p in range(N) if not any(p in s for s in shells)]
best, mo = -1, None
for p in rest:
    nb = sorted(rest, key=lambda q: -K[p, q])[:5]
    nb = [q for q in nb if q != p][:4]
    cand = sorted([p] + nb)
    sc = sum(K[x, y] for x in cand for y in cand if x < y)
    if sc > best:
        best, mo = sc, cand
metals = shells + [[68, 69, 70, 71, 72]] if a.metals == "auto" else shells + [mo]
print('metal sets', metals)
inmetal = set(sum(metals, []))
groups_orb = [set(m) for m in metals]
for p in range(N):
    if p in inmetal:
        continue
    c = np.array([K[p, m].sum() for m in metals])
    for r in np.where(c >= a.share * c.max())[0]:
        groups_orb[r].add(p)
if a.extra:
    for r, m in enumerate(metals):
        cpl = np.array([K[p, m].sum() + 0.0 * J[p, m].sum() for p in range(N)])
        cpl[list(m)] = -1
        for p in np.argsort(cpl)[::-1][:a.extra]:
            groups_orb[r].add(int(p))
if a.neighbors:
    # add the full shells of the `neighbors` metals sharing the most ligand orbitals with each metal
    base = [set(g) for g in groups_orb]
    for x in range(len(metals)):
        sc = [(len(base[x] & base[y]), y) for y in range(len(metals)) if y != x]
        for _, y in sorted(sc, reverse=True)[:a.neighbors]:
            groups_orb[x] |= set(metals[y])
if a.bridges:
    # second set of groups: each metal with its most strongly coupled other metal (by shared-ligand exchange),
    # covering the inter-site metal-ligand-metal pairs that one-centre groups under-fit
    mm = np.zeros((len(metals), len(metals)))
    for x in range(len(metals)):
        for y in range(len(metals)):
            if x != y:
                shared = set(groups_orb[x]) & set(groups_orb[y])
                mm[x, y] = len(shared) + 1e-3 * K[np.ix_(metals[x], metals[y])].sum()
    base = [sorted(g) for g in groups_orb]
    used = set(); bridges = []
    for x in np.argsort(-mm.max(1)):
        y = int(np.argmax(mm[x]))
        key = (min(x, y), max(x, y))
        if key in used:
            ys = np.argsort(-mm[x])
            y = next(int(t) for t in ys if (min(x, int(t)), max(x, int(t))) not in used and int(t) != x)
            key = (min(x, y), max(x, y))
        used.add(key)
        bridges.append(sorted(set(metals[x]) | set(metals[y]) | (set(base[x]) & set(base[y]))))
    groups_orb = base + bridges
else:
    groups_orb = [sorted(g) for g in groups_orb for _ in range(a.per_metal)]
if a.central:
    # one more local group on the central cluster {35..38} plus its strongest exchange partners
    cen = [35, 36, 37, 38]
    cpl = K[:, cen].sum(1); cpl[cen] = -1
    groups_orb.append(sorted(set(cen) | set(int(p) for p in np.argsort(cpl)[::-1][:a.central])))
for g in groups_orb:
    print(len(g), g)
nloc = min(len(groups_orb), a.R - (0 if a.no_global else 1))
groups_orb = groups_orb[:nloc]
pair_of = {}
for k, (x, y) in enumerate(zip(ii, jj)):
    pair_of[(x, y)] = k
eye = np.eye(N)


def site_vectors(Lm, orbs):
    """Eigenvectors of the leaf matrix restricted to each site, and to the strongest site pairs, inside orbs."""
    oset = set(orbs)
    sts = [[o for o in st if o in oset] for st in SITES]
    sts = [x for x in sts if x]
    out = []
    for idx in sts:
        ev, V = np.linalg.eigh(Lm[np.ix_(idx, idx)])
        for k in np.argsort(np.abs(ev))[::-1][:a.per_site]:
            v = np.zeros(N); v[idx] = V[:, k]; out.append(v)
    sc = []
    for x in range(len(sts)):
        for y in range(x + 1, len(sts)):
            sc.append((np.linalg.norm(Lm[np.ix_(sts[x], sts[y])]), x, y))
    sc.sort(reverse=True)
    for _, x, y in sc[:a.pairs_per_leaf]:
        idx = sts[x] + sts[y]
        ev, V = np.linalg.eigh(Lm[np.ix_(idx, idx)])
        for k in np.argsort(np.abs(ev))[::-1][:a.per_site]:
            v = np.zeros(N); v[idx] = V[:, k]; out.append(v)
    return np.array(out)


def local_candidates(orbs, leaves_full):
    cs = [eye[orbs]]
    for x in orbs:
        for y in orbs:
            if x < y:
                cs.append(((eye[x] + eye[y]) / np.sqrt(2))[None]); cs.append(((eye[x] - eye[y]) / np.sqrt(2))[None])
    for row in leaves_full:
        cs.append(site_vectors(unpack(row, z), orbs))
    return np.vstack(cs)


def top_leaves(Mat, C):
    lam, V = np.linalg.eigh(Mat)
    o = np.argsort(lam)[::-1][:C]
    return (V[:, o] * np.sqrt(np.clip(lam[o], 0, None))).T


t0 = time.time()
Res = T.copy()
U = np.zeros((a.R, a.B, N)); W = np.zeros((a.R, a.B, a.C))
order = list(range(a.R))
glob = list(range(nloc, a.R))
seq = (list(range(nloc)) + glob) if a.order == 'local-first' else (glob + list(range(nloc)))
for r in seq:
    if r < nloc:
        orbs = groups_orb[r]
        P = sorted(pair_of[(max(x, y), min(x, y))] for x in orbs for y in orbs if x >= y)
        L = np.zeros((a.C, T.shape[0]))
        L[:, P] = top_leaves(Res[np.ix_(P, P)], a.C)
        cand = local_candidates(orbs, L)
    else:
        L = top_leaves(Res, a.C)
        cs = [eye]
        for row in L:
            cs.append(site_vectors(unpack(row, z), list(range(N))))
        cand = np.vstack(cs)
    u, coef, rn = omp(cand, L, a.B, z)
    U[r] = u; W[r] = coef.T
    ph = u[:, ii] * u[:, jj] * sm
    Ar = coef @ ph                                        # (C, P)
    Res -= Ar.T @ Ar
    print(f'group {r} ({"local" if r < nloc else "global"}): leaf residual {rn:.4f}  |Res| {np.linalg.norm(Res):.4f}  t={time.time()-t0:.0f}s', flush=True)
np.savez(a.out, U=U, W=W)
