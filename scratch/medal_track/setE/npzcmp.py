"""Compare two chemistry npz files key by key (allow_pickle=False)."""
import sys
import numpy as np
a, b = (np.load(p, allow_pickle=False) for p in sys.argv[1:3])
print('keys a', sorted(a.files)); print('keys b', sorted(b.files))
for k in sorted(set(a.files) | set(b.files)):
    if k not in a.files or k not in b.files:
        print(k, 'only in one'); continue
    x, y = a[k], b[k]
    if x.shape != y.shape: print(k, 'shape', x.shape, y.shape); continue
    if x.dtype.kind in 'iub':
        print(f'{k:20s} {str(x.shape):14s} int  differ {int((x != y).sum())}')
    else:
        d = np.abs(x.astype(float) - y.astype(float))
        print(f'{k:20s} {str(x.shape):14s} max|d| {d.max():.3e}  n>0 {int((d > 0).sum())}')
