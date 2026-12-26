"""Zero-divisor test for a2171054 failures under the 4b572141 extractor model (DQI reverse engineering, 25.12).

Hypothesis: a failure is a GF(2^24) division by zero.  In the frontier extractor (results 2026-12-11, section 3) the
divisors are values at a node nu (root of q = x^2 + x + gamma) of the continued-fraction pair (num_m, den_m) of
1/R = Lambda/Omega and of its Wronskian W_m = num_m' den_m + num_m den_m'.  Each is zero with probability 2^-24, so a
real mechanism shows up as zeros in failing shots and (almost) never in clean ones.

For every shot and every m = 0..34 (slots consumed, frontier slot order) and every node, we test num_m(nu),
den_m(nu), W_m(nu) for zero, plus the Omega / Lambda values themselves.

usage: python cf_zero_test.py DQI_DECODE_DIR fail_truepos.txt clean_truepos.txt [order_name]
"""
import re
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from cfmodel import GAMMAS, divq, om_la, pmul_lin  # noqa: E402
from model import inv, mul  # noqa: E402

SLOTS_4B57 = [3169, 3169, 3257, 3257, 3134, 3134, 3302, 3302, 3727, 3727, 3671, 3671, 3792, 3792, 3592, 3592, 3431,
              3431, 3519, 3519, 3384, 3384, 3977, 3977, 3552, 3552, 3921, 3921, 4054, 4054, 3854, 3854, 3633, 3633]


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
    d[:, 1::2] = 0          # coefficient of x^(i-1) is c_i for odd i only
    return d


def val_at(p, g):
    _, r0, r1 = divq(p, g)
    return r0, r1


def m24(a, b, g):
    a0, a1 = a
    b0, b1 = b
    bb = mul(a1, b1)
    return (mul(a0, b0) ^ mul(g, bb), mul(a0, b1) ^ mul(a1, b0) ^ bb)


def is0(v):
    return (v[0] | v[1]) == 0


def events(shots, slots):
    K, POS, VAL = arrays(shots)
    Om, La = om_la(K, POS, VAL)
    num, den = La.copy(), Om.copy()
    gid = {g: i for i, g in enumerate(GAMMAS)}
    S = len(shots)
    ev = [[] for _ in range(S)]
    consumed = set()
    for m in range(len(slots) + 1):
        dn, dd = deriv(num), deriv(den)
        for g in GAMMAS:
            N0, D0 = val_at(num, g), val_at(den, g)
            W = m24(val_at(dn, g), D0, g)
            W2 = m24(N0, val_at(dd, g), g)
            W = (W[0] ^ W2[0], W[1] ^ W2[1])
            tag = 'c' if g in consumed else 'u'
            for name, v in (('num', N0), ('den', D0), ('W', W)):
                z = np.nonzero(is0(v))[0]
                for s in z:
                    ev[s].append((m, g, tag, name))
        if m == len(slots):
            break
        g = slots[m]
        _, n0, n1 = divq(num, g)
        _, d0, d1 = divq(den, g)
        nrm = mul(d0, d0) ^ mul(d0, d1) ^ mul(g, mul(d1, d1))
        ri = inv(nrm)
        i0 = mul(d0 ^ d1, ri)
        i1 = mul(d1, ri)
        a = mul(n0, i0) ^ mul(g, mul(n1, i1))
        b = mul(n0, i1) ^ mul(n1, i0) ^ mul(n1, i1)
        T = num ^ pmul_lin(a, b, den)
        Qt, r0, r1 = divq(T, g)
        num, den = den, Qt
        consumed.add(g)
    return K, ev


def main():
    fails = read_true(sys.argv[2])
    clean = read_true(sys.argv[3])
    slots = SLOTS_4B57
    Kf, evf = events(fails, slots)
    Kc, evc = events(clean, slots)

    def well(K, e):  # only events at m < weight (slot defined)
        return [x for x in e if x[0] < K]

    print(f"{len(fails)} failing, {len(clean)} clean shots; 4b572141 node set and slot order")
    for (idx, _), k, e in zip(fails, Kf, evf):
        w = well(k, e)
        print(f"  fail {idx} k{k}: {len(w)} zero events at m < k: {w[:12]}")
    ncl = sum(1 for k, e in zip(Kc, evc) if well(k, e))
    tot = sum(len(well(k, e)) for k, e in zip(Kc, evc))
    print(f"  clean shots with any zero event at m < k: {ncl} of {len(clean)} ({tot} events)")
    ex = [(idx, well(k, e)) for (idx, _), k, e in zip(clean, Kc, evc) if well(k, e)][:5]
    for idx, w in ex:
        print(f"    clean {idx}: {w[:6]}")


if __name__ == "__main__":
    main()
