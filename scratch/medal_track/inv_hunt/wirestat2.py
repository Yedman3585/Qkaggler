"""wirestat with the correct k classes (x*4^k in [2^20,2^22)) (inv_hunt, 26.12)."""
import sys, numpy as np
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_hunt')
from stload import load, xs
q = load(sys.argv[1])
x = xs()
k = np.full(len(x), -1)
for kk in range(12):
    lo = (1 << 20) >> (2 * kk); hi = (1 << 22) >> (2 * kk)
    k[(x >= max(lo, 1)) & (x < hi)] = kk
wires = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else range(q.shape[0])
for w in wires:
    v = q[w]; s = int(v.sum())
    if s == 0: print(f'q{w}: ZERO'); continue
    ks = []; isk = True
    for kk in range(11):
        m = k == kk
        vv = v[m]
        if vv.min() == vv.max():
            if vv[0]: ks.append(kk)
        else: isk = False; 
    if isk: print(f'q{w}: k-set {ks}')
    else:
        part = [kk for kk in range(11) if v[k == kk].min() != v[k == kk].max()]
        print(f'q{w}: x-dep ones={s/len(v):.3f} varies in classes {part}; const-1 classes {[kk for kk in range(11) if v[k==kk].min()==1]}')
