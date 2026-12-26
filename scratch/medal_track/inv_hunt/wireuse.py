"""Classify every use of a wire in [LO,HI): as XOR target only (CX w -> q) or other (inv_hunt, 26.12).
usage: wireuse.py circ.kmx WIRE LO HI"""
import sys
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
w = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
tgt = 0; other = []
for o in ops[lo:hi]:
    if w not in o['q']: continue
    if o['name'] == 'CX' and o['q'][1] == w and o['q'][0] != w:
        tgt += 1
    else:
        other.append(o)
print('CX-target uses:', tgt)
for o in other: print(o['i'], o['line'], 'depth', o['depth'], o['conds'])
