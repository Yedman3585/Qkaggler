"""Mine the classical Euclid of failing DQI shots for a shared rare coincidence (scratch, 25.12).

usage: python dqi_euclid_mine.py tables.bin fail_truepos.txt clean_truepos.txt [--rev]

Both truepos files are `dqi_euclid ... --idx` outputs (pos/val per shot).  For every shot the syndrome
S_j = sum val * alpha^(j*pos), j = 1..70, is rebuilt and the Euclid on (x^70, S(x)) is run until deg < 35
(S(x) = sum S_(j+1) x^j; with --rev the reversed polynomial).  Per step i we record 12-bit quantities and then
count, per "type" (quantity X at step i, quantity Y at step i+d, relation), how many failing and how many clean
shots show it at least once.  A real mechanism shows one type in (almost) all failing shots and in few clean ones.
"""
import re
import struct
import sys
from collections import defaultdict

import numpy as np


def load_tables(path):
    b = open(path, "rb").read()
    m, n, degree, kmax = struct.unpack_from("<4i", b, 0)
    off = 16 + 8 * (kmax + 1)
    order = (1 << degree) - 1
    antilog = np.frombuffer(b, dtype="<i4", count=order, offset=off)
    logt = np.frombuffer(b, dtype="<i4", count=order + 1, offset=off + 4 * order)
    return m, n, order, antilog.astype(np.int64), logt.astype(np.int64)


M, N, ORD, AL, LG = None, None, None, None, None


def gmul(a, b):
    if a == 0 or b == 0:
        return 0
    return int(AL[(LG[a] + LG[b]) % ORD])


def ginv(a):
    return int(AL[(ORD - LG[a]) % ORD])


def deg(p):
    d = len(p) - 1
    while d >= 0 and p[d] == 0:
        d -= 1
    return d


def read_true(path):
    out = {}
    lines = open(path).read().split("\n")
    for i, line in enumerate(lines):
        mm = re.match(r"^(\d+) k(\d+)", line)
        if mm and i + 1 < len(lines) and "pos/val:" in lines[i + 1]:
            out[int(mm.group(1))] = [tuple(map(int, x.split("/"))) for x in lines[i + 1].split(":")[1].split()]
    return out


def syndrome(pv):
    s = [0] * N
    for p, v in pv:
        for row in range(1, N + 1):
            s[row - 1] ^= int(AL[(LG[v] + row * p) % ORD])
    return s


def euclid_steps(s, rev):
    a = [0] * (N + 1)
    a[N] = 1
    b = list(reversed(s)) if rev else list(s)
    b = b + [0]
    t_prev, t_cur = [0], [1]
    steps = []
    while True:
        db = deg(b)
        if db < N // 2:
            break
        da = deg(a)
        inv = ginv(b[db])
        q = [0] * (da - db + 1)
        while True:
            da = deg(a)
            if da < db:
                break
            c = gmul(a[da], inv)
            q[da - db] = c
            for i in range(db + 1):
                a[i + da - db] ^= gmul(c, b[i])
        # new remainder is a; cofactor t_new = t_prev - q * t_cur
        tn = [0] * max(len(t_prev), len(q) + len(t_cur) - 1)
        for i, x in enumerate(t_prev):
            tn[i] ^= x
        for i, qi in enumerate(q):
            if qi:
                for j, tj in enumerate(t_cur):
                    if tj:
                        tn[i + j] ^= gmul(qi, tj)
        dr = deg(a)
        dt = deg(tn)
        rec = {
            "qdeg": len(q) - 1,
            "u": q[-1], "w": q[0] if len(q) > 1 else 0,
            "lb": b[db], "lb2": b[db - 1] if db >= 1 else 0,
            "lr": a[dr] if dr >= 0 else 0, "lr2": a[dr - 1] if dr >= 1 else 0, "lr3": a[dr - 2] if dr >= 2 else 0,
            "lt": tn[dt] if dt >= 0 else 0, "t0": tn[0],
            "drop": db - dr,
        }
        steps.append(rec)
        a, b = b, a
        t_prev, t_cur = t_cur, tn
    return steps


QUANT = ["u", "w", "lb", "lb2", "lr", "lr2", "lr3", "lt", "t0"]


def events(steps):
    """Set of event types present in this shot."""
    ev = set()
    n = len(steps)
    for i in range(n):
        si = steps[i]
        for x in QUANT:
            vx = si[x]
            if vx == 0:
                ev.add(("zero", x, 0, "abs" if i < 3 or i >= n - 3 else "mid", i - n if i >= n - 3 else i if i < 3 else 0))
            if vx == 1:
                ev.add(("one", x, 0, "", 0))
        for d in (0, 1, 2):
            if i + d >= n:
                continue
            sj = steps[i + d]
            for x in QUANT:
                for y in QUANT:
                    if d == 0 and y <= x:
                        continue
                    vx, vy = si[x], sj[y]
                    if vx and vy:
                        if vx == vy:
                            ev.add(("eq", x, d, y, 0))
                        if gmul(vx, vy) == 1:
                            ev.add(("inv", x, d, y, 0))
        ev.add(("drop", si["drop"], 0, "", 0)) if si["drop"] != 1 else None
    return ev


def main():
    global M, N, ORD, AL, LG
    M, N, ORD, AL, LG = load_tables(sys.argv[1])
    rev = "--rev" in sys.argv
    fails = read_true(sys.argv[2])
    clean = read_true(sys.argv[3])
    cnt_f, cnt_c = defaultdict(int), defaultdict(int)
    for idx, pv in fails.items():
        st = euclid_steps(syndrome(pv), rev)
        print("fail", idx, "k", len(pv), "steps", len(st), "qdegs", sorted(set(s["qdeg"] for s in st)))
        for e in events(st):
            cnt_f[e] += 1
    for idx, pv in clean.items():
        st = euclid_steps(syndrome(pv), rev)
        for e in events(st):
            cnt_c[e] += 1
    nf, nc = len(fails), len(clean)
    rows = []
    for e, cf in cnt_f.items():
        pc = (cnt_c.get(e, 0) + 0.5) / (nc + 1)
        rows.append((cf / nf - pc, cf, cnt_c.get(e, 0), e))
    rows.sort(reverse=True)
    print(f"failing shots {nf}, clean shots {nc}; top event types (fraction in failing minus in clean):")
    for score, cf, cc, e in rows[:25]:
        print(f"  {cf}/{nf} failing, {cc}/{nc} clean  {e}")


if __name__ == "__main__":
    main()
