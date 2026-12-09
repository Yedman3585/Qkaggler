"""Per-x phase error / tolerance from an invsim --dump file and ref.bin."""
import sys, numpy as np
dump, ref = sys.argv[1], sys.argv[2]
with open(ref, 'rb') as f:
    mx = int(np.frombuffer(f.read(8), np.uint64)[0]); target = np.frombuffer(f.read(8 * mx), np.uint64); tol = np.frombuffer(f.read(8 * mx), np.uint64)
with open(dump, 'rb') as f:
    mx2 = int(np.frombuffer(f.read(8), np.uint64)[0]); nr = int(np.frombuffer(f.read(4), np.uint32)[0])
    nwx = (mx2 + 63) // 64
    bits = np.frombuffer(f.read(8 * nr * nwx), np.uint64).reshape(nr, nwx)
    base = np.frombuffer(f.read(8 * mx2), np.uint64)
    ang = np.frombuffer(f.read(8 * nr), np.uint64)
theta = base.copy()
for r in range(nr):
    b = np.unpackbits(bits[r].view(np.uint8), bitorder='little')[:mx2].astype(bool)
    theta = theta + np.where(b, ang[r], np.uint64(0))
err = (theta - target).view(np.int64).astype(np.float64)
ratio = np.abs(err) / tol.astype(np.float64)
x = np.arange(1, mx2 + 1)
k = np.zeros(mx2, int); n = x.copy()
while (n < (1 << 20)).any():
    m = n < (1 << 20); n[m] <<= 2; k[m] += 1
print('worst ratio', ratio.max(), 'at x', x[ratio.argmax()])
margin = tol.astype(np.float64) - np.abs(err)
print('min margin units', margin.min(), 'at x', x[margin.argmin()], '; tol there', tol[margin.argmin()])
for th in (0.5, 0.8, 0.9, 0.95, 0.99, 0.995, 0.998):
    s = ratio > th
    print(f'ratio > {th}: {s.sum():>8} x; by k:', np.bincount(k[s], minlength=11).tolist())
order = np.argsort(margin)[:25]
print('25 smallest margins (x, k, ratio, margin units):')
for i in order: print(f'  x={x[i]:>8} k={k[i]:>2} ratio={ratio[i]:.6f} margin={margin[i]:.4g} tol={tol[i]}')
# what margin would we have if the worst M x's were exact?
srt = np.sort(margin)
for M in (0, 1, 10, 100, 1000, 10000, 100000):
    print(f'min margin after fixing the {M} worst x: {srt[M]:.4g} units  (x{srt[M]/srt[0]:.2f})')
