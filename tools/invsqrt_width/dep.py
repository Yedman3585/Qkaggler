"""For live wires at a snapshot: is the wire a function of the other live wires, and how small a support suffices
(greedy on a subsample, then exact check on all inputs).  Small support = cheap recomputation candidate."""
import sys
import numpy as np

s = np.load(sys.argv[1]); snaps, ops = s["snaps"], s["ops"]
want = [int(v) for v in sys.argv[2].split(",")]
MX = 3133452
rng = np.random.default_rng(1)
sub = np.sort(rng.choice(MX, 400000, replace=False))

def unpack(w):
    return np.unpackbits(w.astype(">u8").view(np.uint8)).reshape(-1, 64)[:, ::-1].reshape(-1)[:MX].astype(np.uint8)

def cond_h(t, key):
    """H(t | key) in bits; key int64 array, t 0/1 array."""
    m = len(t)
    u, inv = np.unique(key, return_inverse=True)
    c = np.bincount(inv, minlength=len(u)).astype(np.float64)
    s1 = np.bincount(inv, weights=t, minlength=len(u))
    p = s1 / c
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    h = np.nan_to_num(h)
    return float((c * h).sum() / m), int(((s1 > 0) & (s1 < c)).sum())

for si, op in enumerate(ops):
    if int(op) not in want:
        continue
    bits = {}
    for q in range(snaps.shape[1]):
        v = unpack(snaps[si, q])
        if v.any() and not v.all():
            bits[q] = v
    live = sorted(bits)
    print(f"op {op}: {len(live)} non-constant live wires")
    for P in live:
        others = [q for q in live if q != P]
        key = np.zeros(MX, np.int64)
        for j, q in enumerate(others):
            key |= bits[q].astype(np.int64) << j
        hall, mixall = cond_h(bits[P].astype(np.float64), key)
        if hall > 0:
            print(f"  q{P:2d}: NOT determined by the other {len(others)} (H {hall:.4f}, mixed groups {mixall})")
            continue
        # greedy support on the subsample
        tP = bits[P][sub].astype(np.float64)
        S = []; ks = np.zeros(len(sub), np.int64); h = 1.0
        while h > 0 and len(S) < 14:
            best = None
            for q in others:
                if q in S:
                    continue
                k2 = ks * 2 + bits[q][sub]
                hh, _ = cond_h(tP, k2)
                if best is None or hh < best[0]:
                    best = (hh, q, k2)
            h, q, ks = best
            S.append(q)
        # exact check of the support on all inputs
        kf = np.zeros(MX, np.int64)
        for q in S:
            kf = kf * 2 + bits[q]
        hf, mf = cond_h(bits[P].astype(np.float64), kf)
        print(f"  q{P:2d}: determined; greedy support {len(S)} wires {['q%d' % q for q in S]}  exact H {hf:.5f} mixed {mf}")
