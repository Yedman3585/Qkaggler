"""Loader model: per pass = caches (1,543 at 1,219 rows, prop. to rows) + products (1,681, fixed), x quality factor."""
import shapecost as sc
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1


def cost(R, B, C, q=1.0, brot=7, J=5):
    m = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=10, beta=brot)
    oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    T_h = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
    rows = 76 + R * B
    T = T_h + 2 * q * (1543 * rows / 1219 + 1681)
    Q = oq['persistent'] + iq['persistent'] + J * brot + max(oq['temporary'], iq['temporary'])
    return T, Q, (sc.F_INV * sc.F_DQI * sc.REF_CHEM / (sc.LAM * T * Q)) ** (1 / 3)


print('shape          public-quality   x1.12 (ThemBones)')
for s in [(9,127,45),(9,111,45),(9,95,45),(9,79,45),(9,63,45),(8,127,45),(7,127,58),(6,127,68),(5,127,81),(5,111,81),(6,111,68),(7,111,58),(8,111,51),(10,95,41),(12,79,34),(9,127,40)]:
    a = cost(*s); b = cost(*s, q=1.12)
    print(f'{str(s):14s} {a[2]:6.2f} (T {a[0]:6.0f}, Q {a[1]})   {b[2]:6.2f}')
