"""Chemistry cost map over the form (R, B, C), with the official heuristic_costs.

ANGLES is modelled as the frontier's per-row loader cost times the number of rows (76 + R*B):
frontier 9x127x45, J 5, brot 7: 6,440 Toffolis for both passes over 1,219 rows.
Run (WSL): PYTHONPATH=$R/kickmix:$R/verifiers $PY formmap.py
"""
import math, sys
from dfthcsos.verify import heuristic_costs

N, BROT, J = 76, 7, 5
LAM = 46.862144816
ANG_FRONT, ROWS_FRONT = 6440.0, 76 + 9 * 127


def cost(R, B, C, ang_per_row=ANG_FRONT / ROWS_FRONT):
    h = heuristic_costs(N, R, B, C, BROT)
    rows = N + R * B
    sel = (rows - 1).bit_length()
    ang = ang_per_row * rows
    T = h["toffoli"] + ang
    # angles family: sel + J*brot persistent + (sel-1) temporary, as in the verifier's model
    persistent = h["persistent_qubits"] + J * BROT
    temp = max(h["temporary_qubits"], sel - 1)
    Q = persistent + temp
    return T, Q, h


T0, Q0, h0 = cost(9, 127, 45)
print(f"frontier 9x127x45: T {T0:.0f} Q {Q0}  heuristic {h0['toffoli']}  "
      f"(outer {h0['outer_state_prep_toffoli']}, inner {h0['inner_state_prep_toffoli']}, "
      f"givens {h0['givens_rotations_toffoli']}), persistent {h0['persistent_qubits']}, temp {h0['temporary_qubits']}")
base = T0 * Q0
rows = []
for R in range(5, 13):
    for B in range(63, 160, 8):
        for C in range(30, 61, 5):
            T, Q, h = cost(R, B, C)
            rows.append((T * Q / base, R, B, C, T, Q, R * B * (75 + C)))
rows.sort()
print("\nforms by T*Q relative to the frontier (params = R*B*(75+C)):")
print(f"{'ratio':>7} {'R':>3} {'B':>4} {'C':>3} {'T':>7} {'Q':>4} {'params':>7} {'overall x':>9}")
seen = 0
for r in rows:
    if r[0] > 1.0:
        break
    if r[0] < 0.70:
        continue
    print(f"{r[0]:7.3f} {r[1]:3d} {r[2]:4d} {r[3]:3d} {r[4]:7.0f} {r[5]:4d} {r[6]:7d} {(1/r[0])**(1/3):9.4f}")
    seen += 1
    if seen > 70:
        break
print("\nsingle-axis moves from 9x127x45:")
for R, B, C in [(9,127,45),(9,119,45),(9,111,45),(9,103,45),(9,95,45),(8,127,45),(7,127,45),(9,127,40),(9,127,35),(10,111,45),(10,103,45),(8,143,45),(9,127,50),(12,95,45),(9,111,40)]:
    T, Q, h = cost(R, B, C)
    print(f"  {R}x{B}x{C}: T {T:7.0f} Q {Q:4d} T*Q/front {T*Q/base:6.3f} -> overall x{(base/(T*Q))**(1/3):.4f}  "
          f"inner {h['inner_state_prep_toffoli']} temp {h['temporary_qubits']} pers {h['persistent_qubits']}")
