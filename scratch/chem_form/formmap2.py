"""Forms with K = R*C >= KMIN ranked by T*Q, loaders priced at LOAD Toffolis/pass per 1,219 rows (linear in rows).
Overall from the public base 33.91788 (public chemistry: 9x127x45 at 3,220/pass)."""
import sys
from dfthcsos.verify import heuristic_costs
N, BROT, J = 76, 7, 5
BASE, PUB_T, PUB_Q = 33.91788, 12862.0, 405
LOAD = float(sys.argv[1]) if len(sys.argv) > 1 else 3620.0
KMIN = int(sys.argv[2]) if len(sys.argv) > 2 else 380
def cost(R, B, C):
    h = heuristic_costs(N, R, B, C, BROT)
    rows = N + R * B
    sel = (rows - 1).bit_length()
    T = h["toffoli"] + 2 * LOAD * rows / 1219.0
    Q = h["persistent_qubits"] + J * BROT + max(h["temporary_qubits"], sel - 1)
    return T, Q, h
out = []
for R in range(6, 19):
    for B in list(range(47, 160, 8)) + [63, 127]:
        for C in range(20, 71):
            if R * C < KMIN or R * C > 520:
                continue
            T, Q, h = cost(R, B, C)
            out.append((T * Q, R, B, C, T, Q))
out = sorted(set(out))
print(f"loaders {LOAD}/pass per 1219 rows; K >= {KMIN}")
print(f"{'R':>3}{'B':>5}{'C':>4}{'K':>5}{'T':>8}{'Q':>5}{'TQ/pub':>8}{'overall':>9}  floor(K)")
import numpy as np
ev = np.load("tprime_eig.npz")["ev"]; pos = np.sort(ev[ev > 0])[::-1]; neg2 = float(np.sum(ev[ev < 0] ** 2))
tail = np.concatenate([np.cumsum((pos ** 2)[::-1])[::-1], [0.0]])
for tq, R, B, C, T, Q in out[:40]:
    r = tq / (PUB_T * PUB_Q)
    print(f"{R:3d}{B:5d}{C:4d}{R*C:5d}{T:8.0f}{Q:5d}{r:8.3f}{BASE*(1/r)**(1/3):9.3f}  {1e3*np.sqrt(neg2+tail[R*C]):.2f}")
for R, B, C in [(9,127,45),(9,111,45),(9,103,45),(9,95,45),(9,87,45),(10,95,40),(12,63,40),(10,79,40),(8,95,50)]:
    T, Q, h = cost(R, B, C); r = T * Q / (PUB_T * PUB_Q)
    print(f"  {R}x{B}x{C}: T {T:.0f} Q {Q} TQ/pub {r:.3f} overall {BASE*(1/r)**(1/3):.3f}")
