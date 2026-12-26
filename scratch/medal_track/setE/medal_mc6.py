"""Private-board Monte Carlo for the 26.12 12:24 board: X6's level is now a public block.

Model (conventions of medal_mc5.py):
  * a team's private score = (public + invsqrt draw noise) * DROP[k], k ~ Poisson(lambda) DQI failures;
  * blocks A1 (33.96825) and A0 (33.96738) both use the DQI 316ce3d9, so they share ONE DQI draw with X6;
    each block has its own invsqrt noise (its members submit byte-identical files);
  * X6 = A1 + delta + own invsqrt noise (our c7a2d44f is unique), shared DQI draw;
  * D6 = A1 + delta + own noise, own DQI draw;
  * block members' second pick: OLD (default 33.96564) with one shared draw of its own;
    everyone else: public - SECOND_GAP with an independent draw;
  * growth until the deadline: --grow G board teams below 33.9600 copy block A1; --add N genuine teams in
    [--add-lo, --add-hi] with own draws; --add-teams low teams join.
usage: python medal_mc6.py LB.csv [--trials T] [--delta 0,2e-6,1.5e-4] [--grow 0,100,300] [--add 0,100,200]
"""
import argparse
import csv
import itertools

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('lb')
ap.add_argument('--trials', type=int, default=3000)
ap.add_argument('--grow', default='0,100,300')
ap.add_argument('--add', default='0,100,200')
ap.add_argument('--add-lo', type=float, default=33.9690)
ap.add_argument('--add-hi', type=float, default=34.1000)
ap.add_argument('--add-teams', type=int, default=600)
ap.add_argument('--lam', type=float, default=0.78)
ap.add_argument('--lam-other', type=float, default=0.9)
ap.add_argument('--tnoise', type=float, default=6.4e-5)
ap.add_argument('--second-gap', type=float, default=0.005)
ap.add_argument('--old', type=float, default=33.96564)
ap.add_argument('--delta', default='0,2e-6,1.5e-4')
ap.add_argument('--lam-d', default=None, help='comma list: private failure rate of the D pick')
ap.add_argument('--dcost', default='0', help='comma list (paired with --lam-d): score change of the D pick')
a = ap.parse_args()

from dqi.verify_submission_dqi import repetition_overhead, clopper_pearson_upper_bound  # noqa: E402
R = np.array([repetition_overhead(clopper_pearson_upper_bound(k, 102400)) for k in range(12)])
DROP = (R[0] / R) ** (1 / 3)
rows = list(csv.DictReader(open(a.lb, encoding='utf-8-sig')))
s_board = np.array([float(r['Score']) for r in rows])
A1, A0 = 33.96825, 33.96738
rng = np.random.default_rng(1)


def pois(lam, size=None):
    return np.minimum(rng.poisson(lam, size), len(R) - 1)


k1 = np.round(s_board, 5)
print(f'board {len(s_board)} teams; block A1 {int((k1 == A1).sum())}, A0 {int((k1 == A0).sum())}; '
      f'above A1 {int((k1 > A1).sum())}; trials {a.trials}; DROP[1] {DROP[1]:.5f}')
LD = [a.lam] if a.lam_d is None else [float(v) for v in a.lam_d.split(',')]
DC = [float(v) for v in a.dcost.split(',')]
DC = DC * len(LD) if len(DC) == 1 else DC
for add, grow, dl, (lamd, dcost) in itertools.product([int(v) for v in a.add.split(',')], [int(v) for v in a.grow.split(',')],
                                       [float(v) for v in a.delta.split(',')], list(zip(LD, DC))):
    s0 = np.concatenate([s_board, np.random.default_rng(7).uniform(a.add_lo, a.add_hi, add),
                         np.full(a.add_teams if add else 0, 30.0)])
    key = np.round(s0, 5)
    low = np.where((key < 33.9600) & (key > 33.90))[0]
    mv = np.random.default_rng(8).choice(low, size=min(grow, len(low)), replace=False)
    s0[mv] = A1; key[mv] = A1
    n = len(s0); SILVER, BRONZE = int(0.05 * n), int(0.10 * n)
    in1, in0 = key == A1, key == A0
    blk = in1 | in0
    lam_t = np.where(s0 > A1 + 1e-6, a.lam_other, a.lam)
    res = {k: np.zeros(3) for k in ['X6', 'D6', 'X6+D6', 'D6+D7']}
    for t in range(a.trials):
        kA = pois(a.lam)
        e1, e0, eO, kO = rng.normal(0, a.tnoise), rng.normal(0, a.tnoise), rng.normal(0, a.tnoise), pois(a.lam)
        p1 = (s0 + rng.normal(0, a.tnoise, n)) * DROP[pois(lam_t)]
        p1[in1] = (A1 + e1) * DROP[kA]
        p1[in0] = (A0 + e0) * DROP[kA]
        p2 = (s0 - a.second_gap + rng.normal(0, a.tnoise, n)) * DROP[pois(lam_t)]
        p2[blk] = (a.old + eO) * DROP[kO]
        bs = np.sort(np.maximum(p1, p2))[::-1]
        x6 = (A1 + dl + rng.normal(0, a.tnoise)) * DROP[kA]
        d6 = (A1 + dl + dcost + rng.normal(0, a.tnoise)) * DROP[pois(lamd)]
        d7 = (A1 + dl + rng.normal(0, a.tnoise)) * DROP[pois(a.lam)]
        for name, v in [('X6', x6), ('D6', d6), ('X6+D6', max(x6, d6)), ('D6+D7', max(d6, d7))]:
            r = 1 + int(np.searchsorted(-bs, -v, side='left'))
            res[name] += [r <= SILVER, SILVER < r <= BRONZE, r > BRONZE]
    print(f'-- add {add} grow {grow} delta {dl:+.1e} D: lam {lamd} dcost {dcost:+.4f}: teams {n}, silver<= {SILVER}, bronze<= {BRONZE}, '
          f'A1 {int(in1.sum())}', flush=True)
    for name, v in res.items():
        v = v / a.trials
        print(f'   {name:6s} silver {v[0]:.3f}  bronze {v[1]:.3f}  none {v[2]:.3f}')
