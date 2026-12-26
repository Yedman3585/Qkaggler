"""CX-target-only windows of each wire (inv_hunt, 26.12).
A window is a maximal op range where the wire is touched only as CX target or X target (debt trick applies).
usage: windows.py circ.kmx LO HI   -> windows overlapping [LO, HI], with start (last use), end (next use) and op there"""
import sys
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
LO, HI = int(sys.argv[2]), int(sys.argv[3])
nq = 36
last_use = [-1] * nq
ntgt = [0] * nq
res = []
for o in ops:
    n, q = o['name'], o['q']
    if n in ('PUSH_CONDITION', 'POP_CONDITION', 'BIT_INVERT', 'NEG') or not q: continue
    tg = []
    us = []
    if n == 'CX': tg = [q[1]]; us = [q[0]]
    elif n == 'X': tg = [q[0]]
    else: us = list(q)
    for w in tg: ntgt[w] += 1
    for w in us:
        s = last_use[w]
        if s < HI and o['i'] > LO and o['i'] - s > 1:
            res.append((w, s, o['i'], o['line'], ntgt[w]))
        last_use[w] = o['i']; ntgt[w] = 0
for r in sorted(res, key=lambda r: -(min(r[2], HI) - max(r[1], LO))):
    ov = min(r[2], HI) - max(r[1], LO)
    if ov < 150: continue
    print(f'q{r[0]:<3d} window ({r[1]}, {r[2]})  overlap {ov:5d}  cx-targets {r[4]:3d}  ends at: {r[3]}')
