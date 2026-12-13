"""T*Q of DF-THC shapes by the verifier's own cost model, loaders modelled per row.

score_chem = lambda_eff * T * Q; overall factor from REF / cost.  Loader cost per pass = rate * rows
(rows = 76 + R*B); public 9x127x45 loaders: 3,220 a pass = 2.64 a row.  Angle temp assumed <= heuristic temp.
"""
import sys, math, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'verifiers'))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

REF_CHEM = 3355599588.3155365
LAM = 46.862
F_INV, F_DQI = 34.54, 80.12
N = 76


def cost(R, B, C, brot=7, J=5, rate=2.64):
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    try:
        oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
        T_h = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
    except ValueError:
        return None
    rows = N + R * B
    T = T_h + 2 * rate * rows
    Q = oq['persistent'] + iq['persistent'] + J * brot + max(oq['temporary'], iq['temporary'])
    score = LAM * T * Q
    overall = (F_INV * F_DQI * REF_CHEM / score) ** (1 / 3)
    return dict(T=T, Q=Q, TQ=T * Q, overall=overall, inner=m.inner_state_prep(), rows=rows,
                temp=max(oq['temporary'], iq['temporary']))


if __name__ == '__main__':
    base = cost(9, 127, 45)
    print('9x127x45', base)
    rows = []
    for R in range(3, 25):
        for C in range(10, 101):
            for B in (31, 47, 63, 79, 95, 111, 127, 143, 159, 175, 191, 223, 255):
                c = cost(R, B, C)
                if c and c['overall'] > 33.0:
                    rows.append((c['overall'], R, B, C, c['T'], c['Q'], c['temp'], R * C, R * B))
    rows.sort(reverse=True)
    # show best few per (RC capacity) class
    print('overall  R   B   C      T    Q temp   RC   RB')
    seen = set()
    for r in rows:
        key = (r[1], r[2])
        if key in seen:
            continue
        seen.add(key)
        if r[7] >= 380:
            print(f'{r[0]:.3f} {r[1]:3d} {r[2]:3d} {r[3]:3d} {r[4]:7.0f} {r[5]:4d} {r[6]:4d} {r[7]:4d} {r[8]:5d}')
        if len(seen) > 60:
            break
