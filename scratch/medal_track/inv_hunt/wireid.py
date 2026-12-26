"""Identify wire values at a moment T with values seen elsewhere (hash match over all x) (inv_hunt, 26.12).
usage: wireid.py circ.kmx circ.hash T [T2 ...]
For each wire at moment T (before op T): the op that last wrote it, and other (op, wire) points with the same value
(=) or complement (~), restricted to a few earliest/latest."""
import sys, numpy as np
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
H = np.fromfile(sys.argv[2], dtype=np.uint64).reshape(-1, 4)
n = len(ops)
# hash of zero vector: need the value for 'zero' wires; take from any op where wire known zero: skip
def targets(o):
    return kmxops.writes(o) if o['name'] not in ('PUSH_CONDITION', 'POP_CONDITION') else []
last = {}
idx = {}
writes_at = []
for o in ops:
    ts = targets(o)
    for t_i, w in enumerate(ts):
        h0, h1 = int(H[o['i'], 2 * t_i]), int(H[o['i'], 2 * t_i + 1])
        idx.setdefault(h0, []).append((o['i'], w, '='))
        idx.setdefault(h1, []).append((o['i'], w, '~'))
    writes_at.append(ts)
for T in map(int, sys.argv[3:]):
    print(f"== moment {T}")
    lastw = {}
    for o in ops[:T]:
        for t_i, w in enumerate(writes_at[o['i']]):
            lastw[w] = (o['i'], int(H[o['i'], 2 * t_i]))
    for w in range(36):
        if w not in lastw:
            print(f" q{w}: never written (input or zero)"); continue
        oi, h = lastw[w]
        m = [e for e in idx.get(h, []) if e[0] != oi]
        far = [e for e in m if abs(e[0] - T) > 50]
        s = ' '.join(f"{e[2]}q{e[1]}@{e[0]}" for e in (far[:4] + (['...'] if len(far) > 8 else []) + far[-4:] if len(far) > 8 else far)) if far else ''
        s = s.replace("=q...@", "...") if s else s
        print(f" q{w}: last write @{oi} ({ops[oi]['line']}); same value elsewhere: {len(m)} " + s[:300])
