"""For given x, find all inputs whose wires (excluding a set) equal x's at each snapshot."""
import sys, numpy as np
d = np.load(sys.argv[1]); S = d['snaps']; ops = list(d['ops'])
nq, NW = S.shape[1], S.shape[2]; MAXX = 3133452
xs = [int(t) for t in sys.argv[2].split(',')]; excl = set(int(t) for t in sys.argv[3].split(','))
for si, op in enumerate(ops):
    B = np.stack([np.unpackbits(S[si, q].view(np.uint8), bitorder='little')[:MAXX] for q in range(nq)])  # nq x MAXX
    keep = [q for q in range(nq) if q not in excl]
    key = np.zeros(MAXX, np.uint64)
    for q in keep: key |= B[q].astype(np.uint64) << np.uint64(q)
    for x in xs:
        tw = np.flatnonzero(key == key[x - 1]) + 1
        n = lambda v: [v * 4 ** j for j in range(11) if (v * 4 ** j) >= 2**20][0]
        print(f'op {op}: x={x} (n={n(x)}) twins (same wires outside {sorted(excl)}): {tw[:12].tolist()}{" ..." if len(tw) > 12 else ""}  ns: {[n(int(t)) for t in tw[:6]]}')
