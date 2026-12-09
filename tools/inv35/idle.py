"""Per qubit: maximal untouched intervals while live, and how many width-36 ops each covers."""
import struct, sys
import numpy as np
ops_path, cnt_path = sys.argv[1], sys.argv[2]; MINLEN = int(sys.argv[3])
with open(ops_path, 'rb') as f:
    n, nq, nb, w = struct.unpack('<QIII', f.read(20)); xq = struct.unpack(f'<{w}I', f.read(4 * w))
    rec = np.frombuffer(f.read(), dtype=np.dtype([('code', 'u1'), ('cond', 'u1'), ('zc', 'u1'), ('pad', 'u1'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4'), ('ang', '<u8')]))
cnt = np.load(cnt_path)
if cnt.ndim > 1: cnt = cnt[:, 0]
at36 = cnt >= 36
cum36 = np.r_[0, np.cumsum(at36)]
NARG = {0: 1, 1: 2, 2: 3, 3: 1, 4: 2, 5: 3, 6: 2, 7: 3, 8: 1, 9: 1, 16: 1}
touch = [[] for _ in range(nq)]
for i in range(n):
    k = int(rec['code'][i]); na = NARG.get(k, 0)
    for q in (int(rec['a'][i]), int(rec['b'][i]), int(rec['c'][i]))[:na]:
        touch[q].append(i)
tot36 = at36.sum(); print('ops at 36:', tot36)
rows = []
for q in range(nq):
    t = [-1] + touch[q] + [n]
    for a, b in zip(t[:-1], t[1:]):
        if b - a - 1 >= MINLEN:
            c36 = cum36[b] - cum36[a + 1]
            if c36: rows.append((c36, q, a + 1, b))
rows.sort(reverse=True)
for c36, q, a, b in rows[:40]:
    print(f'q{q:<3} idle ops {a:>6}-{b:<6} ({b-a:>5} ops) covers {c36:>5} width-36 ops')
# union cover by best single qubit choice per op
best = np.zeros(n, bool)
for c36, q, a, b in rows: best[a:b] = True
print('width-36 ops covered by some idle interval >= MINLEN:', int((best & at36).sum()), 'of', tot36)
