"""Compare chemistry tables: same angle words / tree / shapes?  Print keys that differ.

    python -I cmp_tables.py A.npz B.npz [C.npz ...]
"""
import sys
import numpy as np

zs = [np.load(p) for p in sys.argv[1:]]
keys = sorted(set().union(*[set(z.files) for z in zs]))
base = zs[0]
for k in keys:
    row = []
    for z in zs[1:]:
        if k not in z.files or k not in base.files:
            row.append('missing'); continue
        a, b = np.asarray(base[k]), np.asarray(z[k])
        if a.shape != b.shape:
            row.append(f'shape {a.shape} vs {b.shape}'); continue
        if a.dtype.kind in 'fc':
            d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
            row.append('same' if d == 0 else f'max|d| {d:.3e}')
        else:
            row.append('same' if np.array_equal(a, b) else f'differs at {int((a != b).sum())}')
    print(f'{k:20s} {str(np.asarray(base[k]).shape):16s} ' + ' | '.join(row))
