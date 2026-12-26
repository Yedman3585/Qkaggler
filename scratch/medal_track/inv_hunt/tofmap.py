"""List Toffoli-like gates with executed weight and segment the circuit into clusters (inv_hunt, 26.12).
usage: tofmap.py circ.kmx circ.oc [gap]"""
import struct, sys
sys.path.insert(0, "/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_micro")
import kmxops
ops, regs = kmxops.parse(sys.argv[1])
oc = open(sys.argv[2], "rb").read(); n = len(oc)//8
cnt = struct.unpack("<%dQ" % n, oc)
S = 3133452
gap = int(sys.argv[3]) if len(sys.argv) > 3 else 40
tofs = [o for o in ops if o["name"] in ("CCX", "CCZ", "CSWAP")]
clusters = []
cur = []
for o in tofs:
    if cur and o["i"] - cur[-1]["i"] > gap:
        clusters.append(cur); cur = []
    cur.append(o)
clusters.append(cur)
for c in clusters:
    w = sum(cnt[o["i"]]/S for o in c)
    wires = set()
    for o in c: wires |= set(o["q"])
    print(f"{c[0]['i']:6d}-{c[-1]['i']:6d} n={len(c):3d} w={w:7.3f} wires={len(wires)} " + " ".join(f"{o['name'][1:]}{o['q'][0]},{o['q'][1]},{o['q'][2]}" + (f"@{o['depth']}" if o['depth'] or o['cond'] is not None else "") for o in c[:12]) + (" ..." if len(c) > 12 else ""))
