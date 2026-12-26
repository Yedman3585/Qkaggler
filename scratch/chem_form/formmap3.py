"""Forms with B at block edges (79/95/111/127) and R*C near 405: T, Q and overall from the public base 33.91788."""
import sys
from dfthcsos.verify import heuristic_costs
N, BROT, J = 76, 7, 5
BASE, PUB_T, PUB_Q = 33.91788, 12862.0, 405
def cost(R, B, C, LOAD):
    h = heuristic_costs(N, R, B, C, BROT)
    rows = N + R * B
    sel = (rows - 1).bit_length()
    T = h["toffoli"] + 2 * LOAD * rows / 1219.0
    Q = h["persistent_qubits"] + J * BROT + max(h["temporary_qubits"], sel - 1)
    return T, Q, h
print(f"{'R':>3}{'B':>5}{'C':>4}{'K':>5}{'rows':>6}{'inner':>7}{'T@3224':>8}{'ov@3224':>8}{'T@3620':>8}{'ov@3620':>8}{'Q':>5}")
for B in (79, 95, 111, 127):
    for R in range(7, 19):
        for C in sorted({405 // R, -(-405 // R), -(-380 // R)}):
            T1, Q, h = cost(R, B, C, 3224.0); T2, _, _ = cost(R, B, C, 3620.0)
            r1 = T1 * Q / (PUB_T * PUB_Q); r2 = T2 * Q / (PUB_T * PUB_Q)
            print(f"{R:3d}{B:5d}{C:4d}{R*C:5d}{N+R*B:6d}{h['inner_state_prep_toffoli']:7d}{T1:8.0f}{BASE/r1**(1/3):8.3f}{T2:8.0f}{BASE/r2**(1/3):8.3f}{Q:5d}")
