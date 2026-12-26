"""Rotation columns from invsim --dump: duplicates, complements, constants, GF(2) rank (inv_hunt, 26.12)."""
import sys, numpy as np
f = open(sys.argv[1], 'rb')
max_x = int(np.fromfile(f, np.uint64, 1)[0]); nr = int(np.fromfile(f, np.uint32, 1)[0])
nwx = (max_x + 63) // 64
rb = np.fromfile(f, np.uint64, nr * nwx).reshape(nr, nwx)
base = np.fromfile(f, np.uint64, max_x); ang = np.fromfile(f, np.uint64, nr)
B = np.unpackbits(rb.view(np.uint8), axis=1, bitorder='little')[:, :max_x]
print('rotations', nr, 'max_x', max_x)
for i in range(nr):
    s = int(B[i].sum())
    print(i, 'ones', s, f'{s/max_x:.4f}', 'angle(turns)', int(ang[i]) / 2**64 if ang[i] < 2**63 else (int(ang[i]) - 2**64) / 2**64)
for i in range(nr):
    for j in range(i + 1, nr):
        d = int((B[i] ^ B[j]).sum())
        if d == 0 or d == max_x or d < 2000 or d > max_x - 2000:
            print('pair', i, j, 'hamming', d)
