"""Read model quantities out of one lane's dumped state and compare with the classical model (DQI reverse, 25.12).

The 8,192-shot snapshots (dqitrace) give, for every CF quotient P_k, its 24 bits as GF(2)-affine functions of the
qubits at an op (solve_linear).  Applying those functionals to a single lane's dumped state (dqisim_lane --dump)
reads the circuit's P_k for that shot; we compare with the exact model value for the shot.

usage: python lane_check.py DQI_DECODE_DIR SNAPPREFIX lane_dump.bin truepos.txt SHOTIDX OP[,OP...]
"""
import re
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import cfmodel as M  # noqa: E402
from linfun import solve_linear  # noqa: E402
from model import read_snaps, read_truth  # noqa: E402

A217 = [2066, 2126, 2320, 2326, 2048, 2054, 2120, 2392, 2398, 2138, 2378, 2308, 2068, 2380, 2306, 3104, 2140]
M.GAMMAS[:] = A217
ORDER_IDX = [4, 4, 5, 5, 12, 12, 0, 0, 6, 6, 1, 1, 16, 16, 9, 9, 2, 2, 3, 3, 11, 11, 14, 14, 7, 7, 8, 8, 13, 13, 10,
             10, 15, 15]


def read_lane(path):
    b = open(path, "rb").read()
    o, out = 0, {}
    while o < len(b):
        op = int(np.frombuffer(b[o:o + 8], np.uint64)[0])
        nq = int(np.frombuffer(b[o + 8:o + 12], np.uint32)[0])
        out[op] = np.frombuffer(b[o + 12:o + 12 + nq], np.uint8).copy()
        o += 12 + nq
    return out


def read_true_one(path, idx):
    lines = open(path).read().split("\n")
    for i, line in enumerate(lines):
        mm = re.match(r"^(\d+) k(\d+)", line)
        if mm and int(mm.group(1)) == idx:
            return [tuple(map(int, x.split("/"))) for x in lines[i + 1].split(":")[1].split()]
    raise KeyError(idx)


def bits24(a, b):
    return np.stack([((w >> bit) & 1).astype(np.uint8) for w in (a, b) for bit in range(12)], 1)


def main():
    pre, lane_path, tp, idx = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    ops = [int(v) for v in sys.argv[6].split(",")]
    nq, snaps = read_snaps(pre + "_snaps.bin")
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + "_truth.bin", ns)
    Om, La = M.om_la(K, POS, VAL)
    P, V, _, _ = M.cf(La, Om, ORDER_IDX)
    pv = read_true_one(tp, idx)
    k1 = np.array([len(pv)])
    P1 = np.zeros((1, 35), np.int64)
    V1 = np.zeros((1, 35), np.int64)
    for j, (p, v) in enumerate(pv):
        P1[0, j], V1[0, j] = p, v
    Om1, La1 = M.om_la(k1, P1, V1)
    Pm, Vm, _, _ = M.cf(La1, Om1, ORDER_IDX)
    lane = read_lane(lane_path)
    print(f"shot {idx} k{len(pv)}")
    for op in ops:
        Q = snaps[op].T.astype(np.uint8)
        x = lane[op]
        row = []
        for k, (a, b) in enumerate(P):
            sel = V[k]
            if sel.sum() < 1000:
                row.append(" .")
                continue
            coef, const, ok, _ = solve_linear(Q[sel], bits24(a, b)[sel])
            if not ok.all():
                row.append(" -")
                continue
            got = (coef.astype(np.int64) @ x.astype(np.int64) + const) & 1
            want = bits24(Pm[k][0], Pm[k][1])[0]
            if k >= len(pv):
                row.append(" h" if (got == want).all() else " H")
            else:
                row.append(" =" if (got == want).all() else " X")
        print(f"  op {op:>11,}: " + "".join(row), flush=True)


if __name__ == "__main__":
    main()
