"""Can a T gate be merged into an LP rotation?  Compare the T target's value (qdump) with every rotation
column (invsim --dump): equal, complement, or equal up to a parity with another rotation (inv_hunt, 26.12).
usage: tmerge.py rotdump qdump W1:OP1 ..."""
import sys, numpy as np
f = open(sys.argv[1], 'rb')
max_x = int(np.fromfile(f, np.uint64, 1)[0]); nr = int(np.fromfile(f, np.uint32, 1)[0]); nwx = (max_x + 63) // 64
R = np.unpackbits(np.fromfile(f, np.uint64, nr * nwx).reshape(nr, nwx).view(np.uint8), axis=1, bitorder='little')[:, :max_x]
g = open(sys.argv[2], 'rb')
mx = int(np.fromfile(g, np.uint64, 1)[0]); nq = int(np.fromfile(g, np.uint32, 1)[0]); n = int(np.fromfile(g, np.uint32, 1)[0])
lst = [int(v) for v in np.fromfile(g, np.uint64, n)]
D = np.fromfile(g, np.uint64, n * nq * nwx).reshape(n, nq, nwx)
for qq in sys.argv[3:]:
    w, op = map(int, qq.split(':'))
    v = np.unpackbits(D[lst.index(op), w].view(np.uint8), bitorder='little')[:max_x]
    print(f'q{w}@{op}: ones {int(v.sum())}')
    best = []
    for j in range(nr):
        d = int((v ^ R[j]).sum()); best.append((min(d, max_x - d), j, d))
    best.sort()
    for b in best[:4]: print('   rot', b[1], 'hamming', b[2], '(complement)' if b[2] > max_x // 2 else '')
