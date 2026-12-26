"""Locate the padded locator Lambda_pad = A^2 + x B^2 (and Omega_pad = C^2 + x D^2) in the a2171054 state and check
one lane against the model (DQI reverse engineering, 25.12).

Padding model (tools/dqi_decode/padmodel.py, frontier 11 December): Lambda_pad = Lambda x^[K even]
prod_{j < (35-K)//2} q_TAIL[j], TAIL = the CF node order read backwards.

usage: python lane_check_ab.py DQI_DECODE_DIR SNAPPREFIX OP[,OP...] [lane_dump.bin truepos.txt SHOTIDX]
For every op: which coefficients of A, B, C, D (12 bits each) are affine in the qubits; with a lane: whether the
lane's readout equals the model for that shot.
"""
import re
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import cfmodel as M  # noqa: E402
from linfun import solve_linear  # noqa: E402
from model import EXP, LOG, ORDER, mul, read_snaps, read_truth  # noqa: E402

A217 = [2066, 2126, 2320, 2326, 2048, 2054, 2120, 2392, 2398, 2138, 2378, 2308, 2068, 2380, 2306, 3104, 2140]
M.GAMMAS[:] = A217
NODE_ORDER = [2048, 2054, 2068, 2066, 2120, 2126, 2140, 2138, 2320, 2326, 2308, 2306, 2392, 2398, 2380, 2378, 3104]
TAIL = NODE_ORDER[::-1]


def pad_poly(K):
    S = len(K)
    out = np.zeros((S, 36), np.int64)
    for s in range(S):
        p = [1]
        if K[s] % 2 == 0:
            p = [0] + p
        for j in range((35 - K[s]) // 2):
            q = [TAIL[j], 1, 1]
            r = [0] * (len(p) + 2)
            for i, a in enumerate(p):
                for k2, b in enumerate(q):
                    r[i + k2] ^= int(mul(np.array([a]), np.array([b]))[0])
            p = r
        out[s, :len(p)] = p
    return out


def polymul_rows(A, B):
    out = np.zeros((A.shape[0], A.shape[1] + B.shape[1] - 1), np.int64)
    for i in range(A.shape[1]):
        out[:, i:i + B.shape[1]] ^= mul(A[:, i][:, None], B)
    return out


def sqrt_rows(A):
    return np.where(A == 0, 0, EXP[(LOG[A] * 2048) % ORDER])


def abcd(K, POS, VAL):
    Om, La = M.om_la(K, POS, VAL)
    pad = pad_poly(K)
    Lp = polymul_rows(La, pad)[:, :36]
    Op = polymul_rows(Om, pad)[:, :36]
    return dict(A=sqrt_rows(Lp[:, 0::2]), B=sqrt_rows(Lp[:, 1::2]), C=sqrt_rows(Op[:, 0::2]), D=sqrt_rows(Op[:, 1::2]))


def bits12(w):
    return np.stack([((w >> b) & 1).astype(np.uint8) for b in range(12)], 1)


def read_lane(path):
    b = open(path, "rb").read()
    o, out = 0, {}
    while o < len(b):
        op = int(np.frombuffer(b[o:o + 8], np.uint64)[0])
        nq = int(np.frombuffer(b[o + 8:o + 12], np.uint32)[0])
        out[op] = np.frombuffer(b[o + 12:o + 12 + nq], np.uint8).copy()
        o += 12 + nq
    return out


def main():
    pre = sys.argv[2]
    ops = [int(v) for v in sys.argv[3].split(",")]
    nq, snaps = read_snaps(pre + "_snaps.bin")
    ns = next(iter(snaps.values())).shape[1]
    K, PH, POS, VAL, SYN = read_truth(pre + "_truth.bin", ns)
    P = abcd(K, POS, VAL)
    lane = one = None
    if len(sys.argv) > 6:
        lane = read_lane(sys.argv[4])
        idx = int(sys.argv[6])
        lines = open(sys.argv[5]).read().split("\n")
        for i, line in enumerate(lines):
            mm = re.match(r"^(\d+) k(\d+)", line)
            if mm and int(mm.group(1)) == idx:
                pv = [tuple(map(int, x.split("/"))) for x in lines[i + 1].split(":")[1].split()]
        k1 = np.array([len(pv)])
        P1 = np.zeros((1, 35), np.int64)
        V1 = np.zeros((1, 35), np.int64)
        for j, (p, v) in enumerate(pv):
            P1[0, j], V1[0, j] = p, v
        one = abcd(k1, P1, V1)
    for op in ops:
        Q = snaps[op].T.astype(np.uint8)
        line = []
        for nm in "ABCD":
            T = np.concatenate([bits12(P[nm][:, i]) for i in range(18)], 1)
            coef, const, ok, _ = solve_linear(Q, T)
            ok = ok.reshape(18, 12).all(1)
            s = ""
            for i in range(18):
                if not ok[i]:
                    s += "-"
                    continue
                if lane is None:
                    s += "+"
                    continue
                c = coef[12 * i:12 * i + 12].astype(np.int64)
                got = (c @ lane[op].astype(np.int64) + const[12 * i:12 * i + 12]) & 1
                want = bits12(one[nm][:, i])[0]
                s += "=" if (got == want).all() else "X"
            line.append(f"{nm} {s}")
        print(f"op {op:>11,}: " + "  ".join(line), flush=True)


if __name__ == "__main__":
    main()
