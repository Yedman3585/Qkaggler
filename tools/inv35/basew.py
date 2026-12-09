"""Split the width into long-lived and short-lived qubit intervals (exact liveness from invsim --live)."""
import struct, sys
import numpy as np
ops_path, live_path = sys.argv[1], sys.argv[2]; L = int(sys.argv[3]) if len(sys.argv) > 3 else 300
with open(ops_path, 'rb') as f:
    n, nq, nb, w = struct.unpack('<QIII', f.read(20)); xq = struct.unpack(f'<{w}I', f.read(4 * w))
    rec = np.frombuffer(f.read(), dtype=np.dtype([('code', 'u1'), ('cond', 'u1'), ('zc', 'u1'), ('pad', 'u1'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4'), ('ang', '<u8')]))
live = np.fromfile(live_path, np.uint8).reshape(n, 2)
X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_ = range(10)
state = np.zeros(nq, np.int8); state[list(xq)] = 1
lv = np.zeros((n, nq), bool)
for i in range(n):
    o = rec[i]; code = o['code']
    tq = {X_: [o['a']], R_: [o['a']], HMR_: [o['a']], CX_: [o['b']], CCX_: [o['c']], SWAP_: [o['a'], o['b']], CSWAP_: [o['b'], o['c']]}.get(code, [])
    for t, q in enumerate(tq):
        state[q] = 1 if (live[i, t] & 1) else 0
    lv[i] = state == 1
# intervals
longm = np.zeros_like(lv)
ivs = []
for q in range(nq):
    col = np.r_[0, lv[:, q].astype(int), 0]
    e = np.flatnonzero(np.diff(col)); s, t = e[::2], e[1::2]
    for a, b in zip(s, t):
        ivs.append((q, a, b))
        if b - a >= L: longm[a:b, q] = True
base = longm.sum(1); tot = lv.sum(1)
np.save(sys.argv[4], np.stack([tot, base], 1))
B = 500
print(f'interval length threshold {L}: per {B}-op block  [max total, max base, min base]')
row = []
for k in range(0, n, B):
    row.append(f'{k//1000:>3}k:{tot[k:k+B].max()}/{base[k:k+B].max()}/{base[k:k+B].min()}')
for i in range(0, len(row), 8): print('  '.join(row[i:i+8]))
at36 = tot == 36
print('ops at 36:', at36.sum(), ' of them with base 36:', (at36 & (base == 36)).sum(), 'base 35:', (at36 & (base == 35)).sum(), 'base 34:', (at36 & (base == 34)).sum(), 'base<=33:', (at36 & (base <= 33)).sum())
