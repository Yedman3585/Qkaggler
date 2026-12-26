"""Per rotation and per k-class: which wire at the phase-block start (or its complement / constant) equals the
rotated bit (inv_hunt, 26.12).  usage: rotmap.py state.bin rotdump"""
import sys, numpy as np
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_hunt')
from stload import load, xs
q = load(sys.argv[1])
d = open(sys.argv[2], 'rb').read()
max_x = int(np.frombuffer(d[:8], np.uint64)[0]); nr = int(np.frombuffer(d[8:12], np.uint32)[0])
nwx = (max_x + 63) // 64
rb = np.frombuffer(d[12:12 + nr * nwx * 8], np.uint64).reshape(nr, nwx)
off = 12 + nr * nwx * 8 + max_x * 8
ang = np.frombuffer(d[off:off + nr * 8], np.uint64)
bits = np.unpackbits(rb.view(np.uint8).reshape(nr, -1), axis=1, bitorder='little')[:, :max_x]
x = xs()
# class by leading zero pairs: k such that x*4^k in [2^20, 2^22)
k = np.full(max_x, -1)
for kk in range(12):
    lo = (1 << 20) >> (2 * kk); hi = (1 << 22) >> (2 * kk)
    k[(x >= max(lo, 1)) & (x < hi)] = kk
print('classes', {kk: int((k == kk).sum()) for kk in range(12)})
for r in range(nr):
    a = int(ang[r]); turns = a / 2.0 ** 64
    if turns > 0.5: turns -= 1
    row = []
    for kk in range(12):
        m = k == kk
        if not m.any(): continue
        v = bits[r][m]
        if v.min() == v.max():
            row.append(f"k{kk}:{v[0]}"); continue
        found = None
        for w in range(36):
            u = q[w][m]
            if np.array_equal(u, v): found = f"q{w}"; break
            if np.array_equal(1 - u, v): found = f"~q{w}"; break
        row.append(f"k{kk}:{found if found else '?'}")
    print(f"rot{r:2d} {turns:+.3e} ({np.log2(abs(turns)):6.2f}) " + ' '.join(row))
