"""Monte Carlo of the private board for our final pair (26.12).

Model (leaderboard snapshot CSV as input):
* every DQI draw on the private salt has Poisson(lambda) failures; a draw with k failures costs
  overall(0) - overall(k) (verifier R(eps_plus)), applied to the team's clean score;
* byte-identical public blocks share one draw: B1 33.94667 (f49a1192, lambda 1.10), B2 33.95316 (d2f29d7d, OpenSalt V11),
  B3 33.94354, B4 33.94229, B5 33.93702;
* every other team has its own draw(s);
* --second: each other team also holds a second pick (B2 teams: the B1 file; B1 teams: the B3 file; all others: an
  independent draw at their own score);
* our picks: D1 (a2171054 re-hash, own draw), X1 (B1 bytes), X2 (B2 bytes), D2 (another a2171054 re-hash).
Rank = 1 + number of teams strictly above our best pick.

usage: python medal_mc.py LB.csv [--second] [--lam-other 0.9] [--lam-a217 0.78] [--trials 20000]
       (PYTHONPATH = kickmix : verifiers for the R(eps) table)
"""
import argparse
import csv
import math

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
ap.add_argument('--ties-lose', action='store_true', help='X1/X2 rank just below their blocks (ties at board precision, later submission)')
args = ap.parse_args()

N_SHOTS = 102400
R = np.array([repetition_overhead(clopper_pearson_upper_bound(k, N_SHOTS)) for k in range(12)])
# score drop factor for k failures: overall ~ R^(-1/3)
DROP = (R[0] / R) ** (1 / 3)          # multiply a clean score by DROP[k]

rows = list(csv.DictReader(open(args.csv, encoding='utf-8-sig')))
s = np.array([float(r['Score']) for r in rows])
n = len(s)
SILVER, BRONZE = int(0.05 * n), int(0.10 * n)
BLOCKS = {33.94667: ('B1', args.lam_f49a), 33.95316: ('B2', args.lam_a217), 33.94354: ('B3', args.lam_other),
          33.94229: ('B4', args.lam_other), 33.93702: ('B5', args.lam_other)}
key = np.round(s, 5)
block_of = np.full(n, -1)
names = list(BLOCKS)
for i, v in enumerate(names):
    block_of[key == v] = i
own = block_of < 0
rng = np.random.default_rng(args.seed)
OURS = {'D1': 33.95330, 'D2': 33.95330, 'X1': 33.94670, 'X2': 33.95318}
if args.ties_lose:
    OURS['X1'], OURS['X2'] = 33.94667 - 1e-9, 33.95316 - 1e-9
pairs = [('D1', 'X1'), ('D1', 'X2'), ('X1', 'X2'), ('D1', 'D2')]
res = {p: np.zeros(3) for p in pairs}


def pois(lam, size=None):
    return np.minimum(rng.poisson(lam, size), len(R) - 1)


for t in range(args.trials):
    bk = {v: pois(lam) for v, (_, lam) in BLOCKS.items()}
    priv = np.empty(n)
    k_own = pois(args.lam_other, n)
    priv[own] = s[own] * DROP[k_own[own]]
    for i, v in enumerate(names):
        priv[block_of == i] = s[block_of == i] * DROP[bk[v]]
    if args.second:
        alt = s * DROP[pois(args.lam_other, n)]
        alt[block_of == names.index(33.95316)] = 33.94667 * DROP[bk[33.94667]]
        alt[block_of == names.index(33.94667)] = 33.94354 * DROP[bk[33.94354]]
        priv = np.maximum(priv, alt)
    mine = {'D1': OURS['D1'] * DROP[pois(args.lam_a217)], 'D2': OURS['D2'] * DROP[pois(args.lam_a217)],
            'X1': OURS['X1'] * DROP[bk[33.94667]], 'X2': OURS['X2'] * DROP[bk[33.95316]]}
    srt = np.sort(priv)
    for p in pairs:
        best = max(mine[p[0]], mine[p[1]])
        rank = 1 + (n - np.searchsorted(srt, best, side='right'))
        res[p][0 if rank <= SILVER else 1 if rank <= BRONZE else 2] += 1

print(f'teams {n}, silver <= {SILVER}, bronze <= {BRONZE}, trials {args.trials}, second picks {args.second}, '
      f'lambda other {args.lam_other}, a217 {args.lam_a217}, f49a {args.lam_f49a}, ties lose {args.ties_lose}')
print('drop per failure k=1..3:', ' '.join(f'{33.9533 * (1 - DROP[k]):.4f}' for k in (1, 2, 3)))
for p in pairs:
    a = res[p] / args.trials
    print(f'{p[0]}+{p[1]}:  silver {a[0]:.3f}  bronze {a[1]:.3f}  none {a[2]:.3f}')
