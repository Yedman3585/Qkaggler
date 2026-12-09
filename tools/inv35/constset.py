"""Per wire at each snapshot: value distribution on S3 (n = 0 mod 2^16), T (n = 0 mod 2^8), and overall; plus equality to k bits."""
import sys, numpy as np
d = np.load(sys.argv[1]); S = d['snaps']; ops = list(d['ops'])
nq, NW = S.shape[1], S.shape[2]; MAXX = 3133452
x = np.arange(1, MAXX + 1, dtype=np.int64); n = x.copy(); k = np.zeros_like(x)
while (n < (1 << 20)).any():
    m = n < (1 << 20); n[m] <<= 2; k[m] += 1
S3 = (n % (1 << 16)) == 0; T = (n % 256) == 0
kb = {f'k{j}': ((k >> j) & 1).astype(bool) for j in range(4)}
kb['k>=4'] = k >= 4; kb['k>=8'] = k >= 8
def bits(snap, q):
    v = S[snap, q]
    return np.unpackbits(v.view(np.uint8), bitorder='little')[:MAXX].astype(bool)
wires = [int(t) for t in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(nq)
for si, op in enumerate(ops):
    print(f'--- op {op}')
    for q in wires:
        b = bits(si, q)
        if not b.any(): continue
        def frac(mask): return f'{b[mask].mean():.3f}'
        eqs = [nm for nm, kv in kb.items() if (b == kv).all() or (b == ~kv).all()]
        # value on S3 restricted to k3 = 0 inputs (natural part), on T restricted to k2=k3=0
        nat3 = b[S3 & ~kb['k3']]; natT = b[T & (k < 4)]
        print(f'  q{q:<3} all {b.mean():.3f} | S3&k<8: {nat3.mean():.3f} | T&k<4: {natT.mean():.3f} | S3&k>=8 {b[S3 & kb["k3"]].mean():.3f} | T&4<=k<8 {b[T & (k >= 4) & (k < 8)].mean():.3f} {eqs}')
