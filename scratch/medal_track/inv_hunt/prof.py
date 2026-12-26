"""Profile executed Toffoli weight of an invsqrt kmx by op type and condition depth (inv_hunt, 26.12)."""
import struct, sys
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
oc = open(sys.argv[2], "rb").read(); n = len(oc)//8
cnt = struct.unpack("<%dQ" % n, oc)
S = 3133452
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else n
tab = {}
for o in ops[lo:hi]:
    if o["name"] in ("CCX", "CCZ", "CSWAP"):
        key = (o["name"], o["depth"])
        t = tab.setdefault(key, [0, 0.0]); t[0] += 1; t[1] += cnt[o["i"]]/S
for k in sorted(tab): print(k, tab[k][0], round(tab[k][1], 4))
print("total", round(sum(v[1] for v in tab.values()), 4))
