"""Describe each wire of a dumped state: zero / k-function (k-set) / x-dependent (inv_hunt, 26.12)."""
import sys, numpy as np
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_hunt')
from stload import load, xs, kclass
q = load(sys.argv[1])
x = xs(); k = kclass(x)
for w in range(q.shape[0]):
    v = q[w]
    s = int(v.sum())
    desc = ''
    if s == 0: desc = 'ZERO'
    else:
        ks = []
        isk = True
        for kk in range(11):
            m = k == kk
            if not m.any(): continue
            vv = v[m]
            if vv.min() == vv.max():
                if vv[0]: ks.append(kk)
            else:
                isk = False
        if isk: desc = 'k-set ' + str(ks)
        else:
            # check equals an x bit
            eq = [i for i in range(22) if np.array_equal(v, (x >> i) & 1)]
            desc = f'x-dep, ones={s/len(v):.3f}' + (f' == x{eq}' if eq else '')
    print(f'q{w}: {desc}')
