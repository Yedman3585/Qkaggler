"""Write-only intervals: spans where a qubit is only an XOR target (X/CX/CCX target), never read, reset, swapped.
Prints the longest ones overlapping width-36 ops, with the op that ends them."""
import struct, sys
import numpy as np
ops_path, cnt_path = sys.argv[1], sys.argv[2]; MINLEN = int(sys.argv[3])
with open(ops_path, 'rb') as f:
    n, nq, nb, w = struct.unpack('<QIII', f.read(20)); xq = struct.unpack(f'<{w}I', f.read(4 * w))
    rec = np.frombuffer(f.read(), dtype=np.dtype([('code', 'u1'), ('cond', 'u1'), ('zc', 'u1'), ('pad', 'u1'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4'), ('ang', '<u8')]))
cnt = np.load(cnt_path); cnt = cnt[:, 0] if cnt.ndim > 1 else cnt
cum36 = np.r_[0, np.cumsum(cnt >= 36)]
reads = [[] for _ in range(nq)]
code = rec['code']; A = rec['a']; B = rec['b']; C = rec['c']
for i in range(n):
    k = int(code[i]); a, b, c = int(A[i]), int(B[i]), int(C[i])
    if k == 1: reads[a].append(i)
    elif k == 2: reads[a].append(i); reads[b].append(i)
    elif k == 3 or k == 16: reads[a].append(i)
    elif k == 4: reads[a].append(i); reads[b].append(i)
    elif k == 5: reads[a].append(i); reads[b].append(i); reads[c].append(i)
    elif k == 6: reads[a].append(i); reads[b].append(i)
    elif k == 7: reads[a].append(i); reads[b].append(i); reads[c].append(i)
    elif k in (8, 9): reads[a].append(i)
rows = []
for q in range(nq):
    t = [-1] + reads[q] + [n]
    for a, b in zip(t[:-1], t[1:]):
        if b - a - 1 >= MINLEN:
            c36 = cum36[b] - cum36[a + 1]
            if c36: rows.append((c36, q, a + 1, b))
rows.sort(reverse=True)
for c36, q, a, b in rows[:30]:
    print(f'q{q:<3} write-only ops {a:>6}-{b:<6} ({b-a:>5} ops) covers {c36:>5} width-36 ops; ends at op {b} ({"end" if b == n else ""})')
