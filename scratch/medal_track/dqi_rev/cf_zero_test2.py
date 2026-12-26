"""Zero-divisor test for DQI failures with a given node set and CF slot order (DQI reverse engineering, 25.12).

Extractor model (results 2026-12-11, section 3): CF of R_0 = Lambda/Omega, R = sum_j c_j/(x + X_j), c_j = e_j X_j U(X_j),
U = prod q_i^2.  At every m = 0..34 and every node nu we test num_m(nu), den_m(nu) and the Wronskian W_m(nu) for zero.
Converter model (section 6): Lambda_pad = Lambda x^[K even] prod_{j < (35-K)//2} q_TAIL[j] = A^2 + x B^2,
Omega_pad = C^2 + x D^2, (u, w) = (B, A + a17 B), q-adic Euclid at one node: P = (u/w)(nu), (u, w) <- (w, (u - P w)/q).
We test w_k(nu) for zero for every node as the converter node, k = 0..17.

usage: python cf_zero_test2.py DQI_DECODE_DIR fail_truepos.txt clean_truepos.txt GAMMAS SLOTS
  GAMMAS: comma list of the 17 node constants; SLOTS: comma list of 34 node constants in slot order.
"""
import re
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import cfmodel as M  # noqa: E402
from model import EXP, LOG, ORDER, inv, mul  # noqa: E402

GAM = [int(v) for v in sys.argv[4].split(",")]
SLOTS = [int(v) for v in sys.argv[5].split(",")]
M.GAMMAS[:] = GAM
NODE_ORDER = []
for g in SLOTS:
    if g not in NODE_ORDER:
        NODE_ORDER.append(g)
TAIL = NODE_ORDER[::-1]


def read_true(path):
    out = []
    lines = open(path).read().split("\n")
    for i, line in enumerate(lines):
        mm = re.match(r"^(\d+) k(\d+)", line)
        if mm and i + 1 < len(lines) and "pos/val:" in lines[i + 1]:
            pv = [tuple(map(int, x.split("/"))) for x in lines[i + 1].split(":")[1].split()]
            out.append((int(mm.group(1)), pv))
    return out


def arrays(shots):
    S = len(shots)
    K = np.zeros(S, np.int64)
    POS = np.zeros((S, 35), np.int64)
    VAL = np.zeros((S, 35), np.int64)
    for s, (_, pv) in enumerate(shots):
        K[s] = len(pv)
        for j, (p, v) in enumerate(pv):
            POS[s, j], VAL[s, j] = p, v
    return K, POS, VAL


def deriv(p):
    d = np.zeros_like(p)
    d[:, :-1] = p[:, 1:]
    d[:, 1::2] = 0
    return d


def val_at(p, g):
    _, r0, r1 = M.divq(p, g)
    return r0, r1


def m24(a, b, g):
    a0, a1 = a
    b0, b1 = b
    bb = mul(a1, b1)
    return (mul(a0, b0) ^ mul(g, bb), mul(a0, b1) ^ mul(a1, b0) ^ bb)


def is0(v):
    return (v[0] | v[1]) == 0


def polymul_rows(A, B):
    out = np.zeros((A.shape[0], A.shape[1] + B.shape[1] - 1), np.int64)
    for i in range(A.shape[1]):
        out[:, i:i + B.shape[1]] ^= mul(A[:, i][:, None], B)
    return out


def sqrt_rows(A):
    return np.where(A == 0, 0, EXP[(LOG[A] * 2048) % ORDER])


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


def extractor_events(K, La, Om):
    num, den = La.copy(), Om.copy()
    S = len(K)
    ev = [[] for _ in range(S)]
    consumed = set()
    for m in range(len(SLOTS) + 1):
        dn, dd = deriv(num), deriv(den)
        for g in GAM:
            N0, D0 = val_at(num, g), val_at(den, g)
            W1 = m24(val_at(dn, g), D0, g)
            W2 = m24(N0, val_at(dd, g), g)
            W = (W1[0] ^ W2[0], W1[1] ^ W2[1])
            tag = "slot" if m < len(SLOTS) and g == SLOTS[m] else ("c" if g in consumed else "u")
            for name, v in (("num", N0), ("den", D0), ("W", W)):
                for s in np.nonzero(is0(v))[0]:
                    ev[s].append(("X" if m < K[s] else "Xhi", m, g, tag, name))
        if m == len(SLOTS):
            break
        g = SLOTS[m]
        _, n0, n1 = M.divq(num, g)
        _, d0, d1 = M.divq(den, g)
        nrm = mul(d0, d0) ^ mul(d0, d1) ^ mul(g, mul(d1, d1))
        ri = inv(nrm)
        i0 = mul(d0 ^ d1, ri)
        i1 = mul(d1, ri)
        a = mul(n0, i0) ^ mul(g, mul(n1, i1))
        b = mul(n0, i1) ^ mul(n1, i0) ^ mul(n1, i1)
        T = num ^ M.pmul_lin(a, b, den)
        Qt, r0, r1 = M.divq(T, g)
        num, den = den, Qt
        consumed.add(g)
    return ev


def converter_events(K, La, Om, steps=18):
    pad = pad_poly(K)
    Lp = polymul_rows(La, pad)[:, :36]
    Op = polymul_rows(Om, pad)[:, :35]
    L = 22

    def padL(P):
        out = np.zeros((P.shape[0], L), np.int64)
        out[:, :P.shape[1]] = P
        return out

    A, B = padL(sqrt_rows(Lp[:, 0::2])), padL(sqrt_rows(Lp[:, 1::2]))
    a17 = A[:, 17].copy()
    Am = A ^ mul(a17[:, None], B)
    S = len(K)
    ev = [[] for _ in range(S)]
    for g in GAM:
        u, w = B.copy(), Am.copy()
        for k in range(steps):
            _, w0, w1 = M.divq(w, g)
            z = (w0 | w1) == 0
            for s in np.nonzero(z)[0]:
                if k < 15:
                    ev[s].append(("C", k, g))
            _, u0, u1 = M.divq(u, g)
            nrm = mul(w0, w0) ^ mul(w0, w1) ^ mul(g, mul(w1, w1))
            ri = inv(nrm)
            i0 = mul(w0 ^ w1, ri)
            i1 = mul(w1, ri)
            a = mul(u0, i0) ^ mul(g, mul(u1, i1))
            b = mul(u0, i1) ^ mul(u1, i0) ^ mul(u1, i1)
            T = u ^ M.pmul_lin(a, b, w)
            Qt, r0, r1 = M.divq(T, g)
            u, w = w, Qt
    return ev


def run(shots):
    K, POS, VAL = arrays(shots)
    Om, La = M.om_la(K, POS, VAL)
    ex = extractor_events(K, La, Om)
    cv = converter_events(K, La, Om)
    return K, [a + b for a, b in zip(ex, cv)]


def main():
    fails = read_true(sys.argv[2])
    clean = read_true(sys.argv[3])
    Kf, evf = run(fails)
    Kc, evc = run(clean)
    print(f"{len(fails)} failing, {len(clean)} clean shots; nodes {len(GAM)}, slots {len(SLOTS)}")
    for (idx, _), k, e in zip(fails, Kf, evf):
        print(f"  fail {idx} k{k}: {len(e)} zero events: {e[:10]}")
    cnt = {}
    for e in evc:
        for x in e:
            key = (x[0], x[1], x[3], x[4]) if x[0].startswith("X") else ("C", x[1])
            cnt[key] = cnt.get(key, 0) + 1
    print(f"  clean shots with any event: {sum(1 for e in evc if e)} of {len(clean)}; by kind: "
          f"{sorted(cnt.items(), key=lambda kv: -kv[1])[:40]}")


if __name__ == "__main__":
    main()
