"""For each wire: last touch before LO, first touch after HI, and whether it is touched in [LO,HI) (inv_hunt, 26.12)."""
import sys
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
lo, hi = int(sys.argv[2]), int(sys.argv[3])
for w in range(36):
    inside = [o['i'] for o in ops[lo:hi] if w in o['q']]
    before = [o['i'] for o in ops[:lo] if w in o['q']]
    after = [o['i'] for o in ops[hi:] if w in o['q']]
    if not inside:
        lb = before[-1] if before else None; fa = after[0] if after else None
        print(f"q{w}: idle in window; last touch {lb} ({ops[lb]['line'] if lb is not None else ''}), next touch {fa} ({ops[fa]['line'] if fa is not None else ''})")
    else:
        print(f"q{w}: touched {len(inside)} times in window (first {inside[0]}, last {inside[-1]})")
