"""List T-class Z_POW gates with executed weight (inv_hunt, 26.12)."""
import sys, struct
from fractions import Fraction
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
oc = open(sys.argv[2], "rb").read(); n = len(oc)//8
cnt = struct.unpack("<%dQ" % n, oc)
S = 3133452
tot = 0
for o in ops:
    if o['name'] != 'Z_POW': continue
    h = Fraction(o['ang'])
    if h % Fraction(1, 2) == 0: continue
    if h % Fraction(1, 4) == 0:
        w = cnt[o['i']] / S; tot += w
        print(o['i'], o['line'], 'depth', o['depth'], o['conds'], f'w={w:.4f}')
print('total T-like', tot)
