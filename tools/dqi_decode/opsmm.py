import numpy as np
NAMES = ['X', 'CX', 'CCX', 'Z', 'CZ', 'CCZ', 'SWAP', 'CSWAP', 'R', 'HMR', 'BINV', 'BS0', 'BS1', 'NEG', 'PUSH', 'POP']
OPT = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', 'u2'), ('a', 'u4'), ('b', 'u4'), ('c', 'u4'), ('cb', 'u4')])

def load(path):
    with open(path, 'rb') as f:
        hdr = np.frombuffer(f.read(24), dtype=np.uint32)
        n = int(hdr[0]) | (int(hdr[1]) << 32); nq, nb, ns, ne = (int(x) for x in hdr[2:6])
        S, E = [], []
        for lst, cnt in ((S, ns), (E, ne)):
            for _ in range(cnt):
                k = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
                lst.append(np.frombuffer(f.read(4 * k), dtype=np.uint32).copy())
        off = f.tell()
    ops = np.memmap(path, dtype=OPT, mode='r', offset=off, shape=(n,))
    return ops, nq, nb, S, E

def fmt(o):
    c = int(o['code']); nm = NAMES[c]
    if c in (0, 3, 8): s = f"{nm} q{o['a']}"
    elif c in (1, 4, 6): s = f"{nm} q{o['a']} q{o['b']}"
    elif c in (2, 5, 7): s = f"{nm} q{o['a']} q{o['b']} q{o['c']}"
    elif c == 9: s = f"HMR q{o['a']} b{o['b']}"
    elif c in (10, 11, 12): s = f"{nm} b{o['a']}"
    elif c == 13: s = 'NEG'
    elif c == 14: s = f"PUSH b{o['cb']}" if o['cond'] else 'PUSH'
    else: s = 'POP'
    if o['cond'] and c != 14: s += f" if b{o['cb']}"
    return s
