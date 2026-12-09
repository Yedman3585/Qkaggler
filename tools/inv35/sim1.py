"""Classical single-input trace of an .iops circuit (HMR outcomes 0, so no conditioned op fires).
   sim1.py circuit.iops X1 X2 [LO HI]   -> first ops after which the two traces differ outside the given qubits."""
import struct, sys
import numpy as np
path = sys.argv[1]; xs = [int(sys.argv[2]), int(sys.argv[3])]
ign = set(int(t) for t in sys.argv[4].split(',')) if len(sys.argv) > 4 and sys.argv[4] else set()
with open(path, 'rb') as f:
    n, nq, nb, w = struct.unpack('<QIII', f.read(20)); xq = struct.unpack(f'<{w}I', f.read(4 * w))
    rec = np.frombuffer(f.read(), dtype=np.dtype([('code', 'u1'), ('cond', 'u1'), ('zc', 'u1'), ('pad', 'u1'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4'), ('ang', '<u8')]))
code = rec['code'].tolist(); A = rec['a'].tolist(); B = rec['b'].tolist(); C = rec['c'].tolist(); cond = rec['cond'].tolist(); cb = rec['cb'].tolist()
def run(x):
    q = [0] * nq; bits = [0] * nb
    for i, qq in enumerate(xq): q[qq] = (x >> i) & 1
    stack = []; act = 1
    hist = np.zeros((n, nq), np.uint8)
    for i in range(n):
        k = code[i]
        if k == 14: stack.append(act); act = act & (bits[cb[i]] if cond[i] else 1)
        elif k == 15: act = stack.pop()
        else:
            a = act & (bits[cb[i]] if cond[i] else 1)
            if a:
                if k == 0: q[A[i]] ^= 1
                elif k == 1: q[B[i]] ^= q[A[i]]
                elif k == 2: q[C[i]] ^= q[A[i]] & q[B[i]]
                elif k == 6: q[A[i]], q[B[i]] = q[B[i]], q[A[i]]
                elif k == 7:
                    if q[A[i]]: q[B[i]], q[C[i]] = q[C[i]], q[B[i]]
                elif k in (8, 9):
                    q[A[i]] = 0
                    if k == 9: bits[B[i]] = 0
                elif k == 10: bits[A[i]] ^= 1
                elif k == 11: bits[A[i]] = 0
                elif k == 12: bits[A[i]] = 1
        hist[i] = q
    return hist
H = [run(x) for x in xs]
diff = (H[0] != H[1])
cols = [qq for qq in range(nq) if qq not in ign]
d2 = diff[:, cols].any(axis=1)
idx = np.flatnonzero(d2)
eq = np.flatnonzero(~d2)
start = int(eq[0]) if len(eq) else 0
idx = idx[idx > start]
print('traces first equal (outside ignored) after op', start)
print(f'x={xs[0]} vs x={xs[1]}: first diff (outside {sorted(ign)}) after op', idx[:1].tolist(), '; ops with diff:', len(idx))
if len(idx):
    i0 = idx[0]
    for i in range(max(0, i0 - 3), i0 + 12):
        dq = [qq for qq in range(nq) if diff[i, qq]]
        print(f'  op {i}: code {code[i]} a{A[i]} b{B[i]} c{C[i]} cond{cond[i]}  differing qubits {dq}')
