"""Align reverse moments with forward moments by the number of wires holding identical values (inv_hunt, 26.12).
usage: align.py circ.kmx circ.hash STEP"""
import sys, numpy as np
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
H = np.fromfile(sys.argv[2], dtype=np.uint64).reshape(-1, 4)
step = int(sys.argv[3])
n = len(ops)
cur = {}
# initial hash for x wires: unknown -> use sentinel per wire
sig = []
moments = []
for o in ops:
    if o['i'] % step == 0:
        moments.append(o['i']); sig.append(dict(cur))
    if o['name'] in ('PUSH_CONDITION', 'POP_CONDITION') or o['depth'] > 0 or o['cond'] is not None:
        # conditional writes: values depend on random bits; skip tracking inside (top-level state restored after)
        if o['depth'] > 0 or o['cond'] is not None:
            for t_i, w in enumerate(kmxops.writes(o)): cur[w] = ('cond', o['i'])
        continue
    for t_i, w in enumerate(kmxops.writes(o)):
        cur[w] = (int(H[o['i'], 2 * t_i]), int(H[o['i'], 2 * t_i + 1]))
def score(a, b):
    s = 0
    for w in range(36):
        x, y = a.get(w), b.get(w)
        if x is None or y is None or x[0] == 'cond' or y[0] == 'cond': continue
        if x[0] == y[0] or x[0] == y[1]: s += 1
    return s
fw = [(m, s) for m, s in zip(moments, sig) if m < 12416]
for m, s in zip(moments, sig):
    if m < 13150: continue
    best = max(fw, key=lambda t: score(s, t[1]))
    print(m, '<->', best[0], score(s, best[1]))
