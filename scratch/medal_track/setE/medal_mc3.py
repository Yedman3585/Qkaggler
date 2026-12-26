"""Private-board Monte Carlo with two silver-line blocks (26.12 night).

Blocks (byte-identical public sets share one private DQI draw, Poisson(lambda) failures, k failures cost DROP[k]):
  B0 33.95328  f05f4d57 (Atakan V14 = a2171054 conjugated), lambda 0.78 — new, growing
  B2 33.95316  d2f29d7d (OpenSalt V11), lambda 0.78
  B1 33.94667  f49a1192, lambda 1.10;  B3 33.94354, B4 33.94229, B5 33.93702: lambda_other
Everyone else: own draw, lambda_other.  --second: every team also holds a second pick (B0 -> B2 value and draw,
B2 -> B1, B1 -> B3, others -> same score with an independent draw).
--grow N: N random B2 members (and, past the B2 size, B1 members) move to B0 before the deadline, keeping their old
file as the second pick.
Our candidates: D1 / D2 33.95330 own a2171054 re-hash draws; X3 = top of B0 (better chemistry than 0fd9ad9c), K3
B0 members above it when tied; X2b = B2 value with K2 B2 members above it when tied (earlier ac97465f copies).

usage: python medal_mc3.py LB.csv [--second] [--grow 0,50,100,200] [--k3 0] [--k2 20] [--trials 20000]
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
ap.add_argument('--grow', default='0,50,100,200')
ap.add_argument('--k3', type=int, default=0)
ap.add_argument('--k2', type=int, default=20)
ap.add_argument('--trials', type=int, default=20000)
ap.add_argument('--add', default='0', help='comma list: N extra teams with own genuine gains, public score uniform in [--add-lo, --add-hi]')
ap.add_argument('--delta', default='0', help='comma list: hypothetical genuine gain added to all our picks')
ap.add_argument('--add-lo', type=float, default=33.9540)
ap.add_argument('--add-hi', type=float, default=34.0500)
ap.add_argument('--add-teams', type=int, default=300, help='extra low-scoring teams joining by the deadline (raise the medal ranks)')
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--tnoise', type=float, default=6.4e-5,
                help='std of (private - public) score from the DQI mean-Toffoli draw, per distinct DQI file')
a = ap.parse_args()

N_SHOTS = 102400
R = np.array([repetition_overhead(clopper_pearson_upper_bound(k, N_SHOTS)) for k in range(12)])
DROP = (R[0] / R) ** (1 / 3)
rows = list(csv.DictReader(open(a.csv, encoding='utf-8-sig')))
s_board = np.array([float(r['Score']) for r in rows])
B0, B2, B1, B3 = 33.95328, 33.95316, 33.94667, 33.94354
LAM = {B0: a.lam_a217, B2: a.lam_a217, B1: a.lam_f49a, B3: a.lam_other, 33.94229: a.lam_other,
       33.93702: a.lam_other}
SECOND = {B0: B2, B2: B1, B1: B3}
PAIRS = [('D1', 'X3'), ('D1', 'X2b'), ('X3', 'X2b'), ('D1', 'D2'), ('X3', 'D2')]
rng = np.random.default_rng(a.seed)
print(f'board teams {len(s_board)}, trials {a.trials}, second {a.second}, '
      f'k3 {a.k3}, k2 {a.k2}, lambda other {a.lam_other}, tnoise {a.tnoise}')


def pois(lam, size=None):
    return np.minimum(rng.poisson(lam, size), len(R) - 1)


import itertools
for add, grow, dl in itertools.product([int(v) for v in a.add.split(',')], [int(g) for g in a.grow.split(',')],
                                       [float(v) for v in a.delta.split(',')]):
    s0 = np.concatenate([s_board, np.random.default_rng(7).uniform(a.add_lo, a.add_hi, add),
                         np.full(a.add_teams if add else 0, 30.0)])
    n = len(s0)
    SILVER, BRONZE = int(0.05 * n), int(0.10 * n)
    s = s0.copy()
    key = np.round(s, 5)
    old = key.copy()                       # value of the second pick for movers
    pool = list(rng.permutation(np.where(key == B2)[0])) + list(rng.permutation(np.where(key == B1)[0]))
    movers = np.array(pool[:grow], int)
    s[movers] = B0; key[movers] = B0
    blk_vals = list(LAM)
    block_of = np.full(n, -1)
    for i, v in enumerate(blk_vals):
        block_of[key == v] = i
    own = block_of < 0
    nb0 = int((key == B0).sum())
    res = {p: np.zeros(3) for p in PAIRS}
    single = {c: np.zeros(3) for c in ('D1', 'X3', 'X2b')}
    for t in range(a.trials):
        bk = {v: pois(lam) for v, lam in LAM.items()}
        priv = np.empty(n)
        no = int(own.sum())
        priv[own] = (s[own] + rng.normal(0, a.tnoise, no)) * DROP[pois(a.lam_other, no)]
        eb = {v: rng.normal(0, a.tnoise) for v in blk_vals}
        for i, v in enumerate(blk_vals):
            m = block_of == i
            priv[m] = (v + eb[v]) * DROP[bk[v]]
        if a.second:
            alt = (s + rng.normal(0, a.tnoise, n)) * DROP[pois(a.lam_other, n)]
            for v, w in SECOND.items():
                m = key == v
                alt[m] = (w + eb[w]) * DROP[bk[w]]
            mv = movers
            if len(mv):
                alt[mv] = np.array([(o + eb[o]) * DROP[bk[o]] if o in bk else 0.0 for o in old[mv]])
            priv = np.maximum(priv, alt)
        srt = np.sort(priv)

        def rank(val, tied_block=None, k_above=0):
            above = n - np.searchsorted(srt, val, side='right')
            if tied_block is not None:
                tied = int(np.sum(priv == val))
                above += min(k_above, tied)
            return 1 + above
        if dl == 0:
            mine = {'D1': rank((33.95330 + rng.normal(0, a.tnoise)) * DROP[pois(a.lam_a217)]),
                    'D2': rank((33.95330 + rng.normal(0, a.tnoise)) * DROP[pois(a.lam_a217)]),
                    'X3': rank((B0 + eb[B0]) * DROP[bk[B0]], B0, a.k3), 'X2b': rank((B2 + eb[B2]) * DROP[bk[B2]], B2, a.k2)}
        else:
            mine = {'D1': rank((33.95330 + dl + rng.normal(0, a.tnoise)) * DROP[pois(a.lam_a217)]),
                    'D2': rank((33.95330 + dl + rng.normal(0, a.tnoise)) * DROP[pois(a.lam_a217)]),
                    'X3': rank((B0 + dl + eb[B0]) * DROP[bk[B0]]), 'X2b': rank((B2 + dl + eb[B2]) * DROP[bk[B2]])}
        for p in PAIRS:
            r = min(mine[p[0]], mine[p[1]])
            res[p][0 if r <= SILVER else 1 if r <= BRONZE else 2] += 1
        for c in single:
            r = mine[c]
            single[c][0 if r <= SILVER else 1 if r <= BRONZE else 2] += 1
    print(f'-- add {add} (teams {n}, silver <= {SILVER}), grow {grow}, delta {dl:+.4f}: B0 members {nb0}')
    for c, v in single.items():
        v = v / a.trials
        print(f'   {c:4s} alone   silver {v[0]:.3f}  bronze {v[1]:.3f}  none {v[2]:.3f}')
    for p, v in res.items():
        v = v / a.trials
        print(f'   {p[0]}+{p[1]:4s} silver {v[0]:.3f}  bronze {v[1]:.3f}  none {v[2]:.3f}')
