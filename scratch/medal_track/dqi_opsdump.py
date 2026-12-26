"""Print the non-CX ops of a dqisim ops file in a range (scratch, 25.12).

usage: python dqi_opsdump.py circuit.ops FIRST COUNT [--all]
"""
import sys

import numpy as np

NAMES = ["X", "CX", "CCX", "Z", "CZ", "CCZ", "SWAP", "CSWAP", "R", "HMR", "BINV", "BS0", "BS1", "NEG", "PUSH", "POP"]
DT = np.dtype([("code", "u1"), ("cond", "u1"), ("pad", "u2"), ("a", "u4"), ("b", "u4"), ("c", "u4"), ("cb", "u4")])


def open_ops(path):
    f = open(path, "rb")
    n = int(np.fromfile(f, dtype=np.uint64, count=1)[0])
    nq, nb, ns, ne = (int(x) for x in np.fromfile(f, dtype=np.uint32, count=4))
    for _ in range(ns + ne):
        k = int(np.fromfile(f, dtype=np.uint32, count=1)[0])
        f.seek(4 * k, 1)
    off = f.tell()
    f.close()
    return np.memmap(path, dtype=DT, mode="r", offset=off, shape=(n,)), nq, nb


def fmt(o):
    c = int(o["code"])
    a, b, cc, cb = int(o["a"]), int(o["b"]), int(o["c"]), int(o["cb"])
    if c in (0, 3, 8):
        s = f"q{a}"
    elif c in (1, 4, 6):
        s = f"q{a} q{b}"
    elif c in (2, 5, 7):
        s = f"q{a} q{b} q{cc}"
    elif c == 9:
        s = f"q{a} b{b}"
    elif c in (10, 11, 12):
        s = f"b{a}"
    elif c == 14:
        s = f"b{cb}" if o["cond"] else "(all)"
        return f"PUSH {s}"
    else:
        s = ""
    if o["cond"]:
        s += f" if b{cb}"
    return f"{NAMES[c]} {s}"


def main():
    ops, nq, nb = open_ops(sys.argv[1])
    lo, cnt = int(sys.argv[2]), int(sys.argv[3])
    show_all = "--all" in sys.argv
    seg = np.asarray(ops[lo:lo + cnt])
    for i in range(len(seg)):
        if not show_all and int(seg[i]["code"]) == 1:
            continue
        print(lo + i, fmt(seg[i]))


if __name__ == "__main__":
    main()
