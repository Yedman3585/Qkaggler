"""medal_mc.py with X2 placed INSIDE its block (26.12): K members of the 33.95316 block rank above X2.

Within the block every member shares the DQI (d2f29d7d) and invsqrt (064a11bf) draws, so the private order inside
it is the chemistry cost, then submission time.  Members with a better chemistry npz (ac97465f, 0.04753) or an equal
one submitted earlier sit above X2.  Prints silver/bronze/none of D1+X2 for each K.

usage: python medal_mc_k.py LB.csv [--second] [--k 0,5,10,20,40,98] [--trials 20000]
"""
import argparse
import csv

import numpy as np
from dqi.verify_submission_dqi import clopper_pearson_upper_bound, repetition_overhead

ap = argparse.ArgumentParser()
ap.add_argument('csv')
ap.add_argument('--second', action='store_true')
ap.add_argument('--lam-other', type=float, default=0.9)
ap.add_argument('--lam-a217', type=float, default=0.78)
ap.add_argument('--lam-f49a', type=float, default=1.10)
ap.add_argument('--trials', type=int, default=20000)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--k', default='0,5,10,20,30,40,60,98')
args = ap.parse_args()
KS = [int(v) for v in args.k.split(',')]

N_SHOTS = 102400
R = np.array([repetition_overhead(clopper_pearson_upper_bound(k, N_SHOTS)) for k in range(12)])
DROP = (R[0] / R) ** (1 / 3)

rows = list(csv.DictReader(open(args.csv, encoding='utf-8-sig')))
s = np.array([float(r['Score']) for r in rows])
n = len(s)
SILVER, BRONZE = int(0.05 * n), int(0.10 * n)
BLOCKS = {33.94667: args.lam_f49a, 33.95316: args.lam_a217, 33.94354: args.lam_other,
          33.94229: args.lam_other, 33.93702: args.lam_other}
key = np.round(s, 5)
names = list(BLOCKS)
block_of = np.full(n, -1)
for i, v in enumerate(names):
    block_of[key == v] = i
own = block_of < 0
b2 = block_of == names.index(33.95316)
print(f'teams {n}, silver <= {SILVER}, bronze <= {BRONZE}, B2 members {int(b2.sum())}, trials {args.trials}, '
      f'second {args.second}, lambda other {args.lam_other}')
rng = np.random.default_rng(args.seed)
res = {k: np.zeros(3) for k in KS}
x2_rank_hist = []


def pois(lam, size=None):
    return np.minimum(rng.poisson(lam, size), len(R) - 1)


for t in range(args.trials):
    bk = {v: pois(lam) for v, lam in BLOCKS.items()}
    priv = np.empty(n)
    k_own = pois(args.lam_other, n)
    priv[own] = s[own] * DROP[k_own[own]]
    for i, v in enumerate(names):
        priv[block_of == i] = s[block_of == i] * DROP[bk[v]]
    if args.second:
        alt = s * DROP[pois(args.lam_other, n)]
        alt[b2] = 33.94667 * DROP[bk[33.94667]]
        alt[block_of == names.index(33.94667)] = 33.94354 * DROP[bk[33.94354]]
        priv = np.maximum(priv, alt)
    d1 = 33.95330 * DROP[pois(args.lam_a217)]
    x2 = 33.95316 * DROP[bk[33.95316]]
    srt = np.sort(priv)
    r_d1 = 1 + (n - np.searchsorted(srt, d1, side='right'))
    above_x2 = n - np.searchsorted(srt, x2, side='right')
    tied = int(np.sum(priv[b2] == x2))            # block members whose best pick is the block value
    for k in KS:
        r_x2 = 1 + above_x2 + min(k, tied)
        r = min(r_d1, r_x2)
        res[k][0 if r <= SILVER else 1 if r <= BRONZE else 2] += 1
    x2_rank_hist.append(1 + above_x2)
for k in KS:
    a = res[k] / args.trials
    print(f'K={k:3d}  D1+X2: silver {a[0]:.3f}  bronze {a[1]:.3f}  none {a[2]:.3f}')
h = np.array(x2_rank_hist)
print('X2 rank at the top of its block: quantiles 10/25/50/75/90%:', np.percentile(h, [10, 25, 50, 75, 90]).astype(int).tolist(),
      ' silver line', SILVER)
