"""Zero-wire map from invstate live output (inv_hunt, 26.12). usage: livemap.py circ.live LO HI [STEP]
prints, for ops in [LO,HI), the count of nonzero wires after the op and the list of all-zero wires (changes only)."""
import sys, numpy as np
a = np.fromfile(sys.argv[1], dtype=np.uint64).reshape(-1, 2)
lo, hi = int(sys.argv[2]), int(sys.argv[3])
prev = None
for i in range(lo, min(hi, len(a))):
    nz = int(a[i, 0])
    zero = [q for q in range(36) if not (nz >> q) & 1]
    if zero != prev:
        print(i, 36 - len(zero), "zero:", zero)
        prev = zero
