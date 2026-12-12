"""Executed Toffolis (from the profile's per-op expectation) controlled by each root-bit wire, split by region."""
import sys
import numpy as np

tof = np.load(sys.argv[1])["tof"]
regions = [(0, 6000, "pre-MAIN"), (6000, 9110, "MAIN fwd"), (9110, 12000, "END"), (12000, 24000, "MAIN rev"),
           (24000, 40000, "late rev")]
acc = {}
with open(sys.argv[2]) as f:
    for line in f:
        i, s = line.rstrip("\n").split("\t", 1)
        i = int(i)
        p = s.split()
        if p[0] not in ("CCX", "CCZ", "CSWAP") or tof[i] == 0:
            continue
        ctl = p[1:3] if p[0] != "CSWAP" else p[1:2]
        for q in set(ctl):
            for a, b, name in regions:
                if a <= i < b:
                    acc[(q, name)] = acc.get((q, name), 0.0) + tof[i]
for q in ["q15", "q16", "q17", "q18", "q19", "q20", "q21"]:
    print(q, "  ".join(f"{name} {acc.get((q, name), 0):6.1f}" for _, _, name in regions),
          f"  total {sum(acc.get((q, n), 0) for _, _, n in regions):6.1f}")
print("all executed Toffolis", round(float(tof.sum()), 2))
