"""Private-board Monte Carlo for the 26.12 afternoon board (V36 block 33.96738; our X6 = block + invsqrt gain, shared draw; D6 own draw).

Model (same conventions as medal_mc3.py):
  * a team's private score = (public + draw noise) * DROP[k], k ~ Poisson(lambda) DQI failures, DROP[k] from R(eps);
  * the block A (33.96564, 316ce3d9 DQI, byte-identical zips) shares ONE draw (noise and k);
  * every team also holds a second pick: public - SECOND_GAP with an independent draw (block members: 33.95330 sets,
    one shared draw for the old 33.95330 block);
  * growth until the deadline: --grow G board teams below 33.9600 copy block A; --add N new teams with genuine gains,
    public uniform in [--add-lo, --add-hi], own draws; --add-teams low teams join (medal ranks scale with teams).
Our picks: X4 = top of block A (shared draw, above every member), D4 = own draw at 33.96563.
usage: python medal_mc4.py LB.csv [--trials T] [--grow 0,100] [--add 0,100,200] [--delta 0]
"""
import argparse, csv, itertools, math
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('lb')
ap.add_argument('--trials', type=int, default=4000)
ap.add_argument('--grow', default='0,100,300')
ap.add_argument('--add', default='0,100,200,400')
ap.add_argument('--add-lo', type=float, default=33.9660)
ap.add_argument('--add-hi', type=float, default=34.1000)
ap.add_argument('--add-teams', type=int, default=600)
ap.add_argument('--lam', type=float, default=0.78, help='private failures, public decoder family')
ap.add_argument('--lam-other', type=float, default=0.9, help='teams above the frontier (unknown decoders)')
ap.add_argument('--tnoise', type=float, default=6.4e-5)
ap.add_argument('--second-gap', type=float, default=0.005)
ap.add_argument('--delta', default='0')
ap.add_argument('--gain', type=float, default=0.00087, help='our invsqrt gain over block A')
ap.add_argument('--lam-d', type=float, default=None, help='private failures of the D pick (default: --lam)')
ap.add_argument('--dcost', default='0', help='score change of the D pick (e.g. -0.0065 for +180 Toffolis a shot)')
a = ap.parse_args()
GAIN = a.gain

from dqi.verify_submission_dqi import repetition_overhead, clopper_pearson_upper_bound
R = np.array([repetition_overhead(clopper_pearson_upper_bound(k, 102400)) for k in range(12)])
DROP = (R[0] / R) ** (1 / 3)
rows = list(csv.DictReader(open(a.lb, encoding='utf-8-sig')))
s_board = np.array([float(r['Score']) for r in rows])
A, OLD = 33.96738, 33.96564
rng = np.random.default_rng(1)
def pois(lam, size=None):
    return np.minimum(rng.poisson(lam, size), len(R) - 1)
print(f'board {len(s_board)} teams, block A {int((np.round(s_board, 5) == A).sum())}, trials {a.trials}, '
      f'lam {a.lam}, lam_other {a.lam_other}, DROP[1] {DROP[1]:.5f}')
LAMD = a.lam if a.lam_d is None else a.lam_d
for add, grow, dl in itertools.product([int(v) for v in a.add.split(',')], [int(v) for v in a.grow.split(',')],
                                       [float(v) for v in a.dcost.split(',')]):
    s0 = np.concatenate([s_board, np.random.default_rng(7).uniform(a.add_lo, a.add_hi, add),
                         np.full(a.add_teams if add else 0, 30.0)])
    key = np.round(s0, 5)
    low = np.where((key < 33.9600) & (key > 33.90))[0]
    mv = np.random.default_rng(8).choice(low, size=min(grow, len(low)), replace=False)
    s0[mv] = A; key[mv] = A
    n = len(s0); SILVER, BRONZE = int(0.05 * n), int(0.10 * n)
    inA = key == A; inOld = key == OLD
    lam_t = np.where(s0 > 33.9660, a.lam_other, a.lam)
    res = {k: np.zeros(3) for k in ['X6', 'D6', 'X6+D6']}
    for t in range(a.trials):
        kA, eA = pois(a.lam), rng.normal(0, a.tnoise)
        kO, eO = pois(a.lam), rng.normal(0, a.tnoise)
        p1 = (s0 + rng.normal(0, a.tnoise, n)) * DROP[pois(lam_t)]
        p1[inA] = (A + eA) * DROP[kA]
        p2 = (s0 - a.second_gap + rng.normal(0, a.tnoise, n)) * DROP[pois(lam_t)]
        p2[inA] = (OLD + eO) * DROP[kO]
        p2[inOld] = (OLD - a.second_gap + rng.normal(0, a.tnoise, int(inOld.sum()))) * DROP[pois(a.lam, int(inOld.sum()))]
        p1[inOld] = (OLD + eO) * DROP[kO]
        best = np.maximum(p1, p2)
        bs = np.sort(best)[::-1]
        x4 = (A + GAIN + eA) * DROP[kA]
        d4 = (A + GAIN + dl + rng.normal(0, a.tnoise)) * DROP[pois(LAMD)]
        for name, v, top_of_A in [('X6', x4, True), ('D6', d4, False), ('X6+D6', max(x4, d4), x4 >= d4)]:
            # rank = 1 + number of teams strictly above; X4 sits above the block members it ties with
            r = 1 + int(np.searchsorted(-bs, -v, side='left'))
            if False:
                r = 1 + int((bs > v + 1e-12).sum())
            res[name] += [r <= SILVER, SILVER < r <= BRONZE, r > BRONZE]
    print(f'-- add {add} grow {grow} D: lam {LAMD} dcost {dl:+.4f}: teams {n}, silver<= {SILVER}, bronze<= {BRONZE}, block A {int(inA.sum())}')
    for name, v in res.items():
        v = v / a.trials
        print(f'   {name:6s} silver {v[0]:.3f}  bronze {v[1]:.3f}  none {v[2]:.3f}')
