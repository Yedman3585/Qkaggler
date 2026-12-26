import sys
import numpy as np
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_block')
from endflags import load, run
from analyze_invsqrt import SPEC
path = sys.argv[1]
pts = [int(a) for a in sys.argv[2:]]
prog, x_ids, nq = load(path)
xs = np.arange(1, SPEC.max_x + 1, 7, dtype=np.uint64)
snaps, _, _ = run(prog, x_ids, nq, xs, snap_at=set(pts))
for p in pts:
    st = snaps[p][0]
    z = [q for q in range(nq) if st[q] == 0]
    print(p, 'zero wires', z)
