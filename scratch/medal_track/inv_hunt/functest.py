"""Is wire T a function of the other wires at a dumped moment? (inv_hunt, 26.12) usage: functest.py dump.bin T [exclude...]"""
import sys, numpy as np
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_hunt')
from stload import load
q = load(sys.argv[1])
T = int(sys.argv[2]); excl = set(int(a) for a in sys.argv[3:])
others = [w for w in range(q.shape[0]) if w != T and w not in excl]
key = np.zeros(q.shape[1], dtype=np.uint64)
for i, w in enumerate(others):
    key |= q[w].astype(np.uint64) << np.uint64(i)
order = np.argsort(key, kind='stable')
ks = key[order]; vs = q[T][order]
same = ks[1:] == ks[:-1]
conflict = same & (vs[1:] != vs[:-1])
print('distinct other-states', len(np.unique(ks)), 'of', len(ks), '; conflicts', int(conflict.sum()))
