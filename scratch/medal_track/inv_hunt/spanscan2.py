"""Write targets for spanscan from a qdump file: value of wire W before op OP, XORs of them, as x-sets.
usage: spanscan2.py qdump.bin out.txt name=W:OP ... name=xor:n1:n2 ... (inv_hunt, 26.12)"""
import sys, numpy as np
g = open(sys.argv[1], 'rb')
mx = int(np.fromfile(g, np.uint64, 1)[0]); nq = int(np.fromfile(g, np.uint32, 1)[0]); n = int(np.fromfile(g, np.uint32, 1)[0])
lst = [int(v) for v in np.fromfile(g, np.uint64, n)]; nwx = (mx + 63) // 64
D = np.fromfile(g, np.uint64, n * nq * nwx).reshape(n, nq, nwx)
vals = {}
out = open(sys.argv[2], 'w')
for spec in sys.argv[3:]:
    name, rhs = spec.split('=')
    p = rhs.split(':')
    if p[0] == 'xor': v = vals[p[1]] ^ vals[p[2]]
    else:
        w, op = int(p[0]), int(p[1]); v = np.unpackbits(D[lst.index(op), w].view(np.uint8), bitorder='little')[:mx]
    vals[name] = v
    xs = np.nonzero(v)[0] + 1
    out.write(name + ' ' + ' '.join(map(str, xs.tolist())) + '\n')
    print(name, 'ones', len(xs))
