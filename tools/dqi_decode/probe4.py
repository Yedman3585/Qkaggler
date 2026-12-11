"""Find which live qubits are linear functions of the (monic) error locator's coefficients, the evaluator's, or the
syndromes, at given ops.  Uses only shots with k == kk so the locator degree is fixed."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); from model import *
pre = sys.argv[2]; ops = [int(x) for x in sys.argv[3].split(',')]; kk = int(sys.argv[4])
nq, snaps = read_snaps(pre + '_snaps.bin'); ns = next(iter(snaps.values())).shape[1]
K, PH, POS, VAL, SYN = read_truth(pre + '_truth.bin', ns)
sel = K == kk; n = int(sel.sum()); print('shots with k =', kk, ':', n)
X = EXP[POS[sel, :kk] % ORDER]; E = VAL[sel, :kk]
# monic locator Lam(x) = prod (x - X_j), coefficients Lam_0..Lam_k
lam = [np.ones(n, np.int64)]
for j in range(kk):
    new = [np.zeros(n, np.int64) for _ in range(len(lam) + 1)]
    for d, c in enumerate(lam):
        new[d + 1] ^= c; new[d] ^= mul(c, X[:, j])
    lam = new
# residues c_j = e_j X_j U(X_j); numerator Nn(x) = sum c_j prod_{i != j}(x - X_i)  (R = Nn/Lam)
UX = peval(U_poly(), X); C = mul(mul(E, X), UX)
num = [np.zeros(n, np.int64) for _ in range(kk)]
for j in range(kk):
    part = [np.ones(n, np.int64)]
    for i in range(kk):
        if i == j: continue
        new = [np.zeros(n, np.int64) for _ in range(len(part) + 1)]
        for d, c in enumerate(part):
            new[d + 1] ^= c; new[d] ^= mul(c, X[:, i])
        part = new
    for d in range(kk): num[d] ^= mul(part[d], C[:, j])
one = to_int(np.ones(n, np.uint8))
def span_of(words):
    return Span([one] + [to_int(b) for w in words for b in word_bits(w)])
SL = span_of(lam[:-1]); SN = span_of(num); SB = span_of(lam[:-1] + num)
SS = span_of([SYN[sel, r] for r in range(70)])
for op in ops:
    b = snaps[op][:, sel]
    live = [q for q in range(nq) if b[q].any() and not b[q].all()]
    Q = {q: to_int(b[q]) for q in live}
    inL = [q for q in live if SL.contains(Q[q])]; inN = [q for q in live if SN.contains(Q[q])]
    inB = [q for q in live if SB.contains(Q[q])]; inS = [q for q in live if SS.contains(Q[q])]
    print(f'op {op:,}: live {len(live)} | in span(monic locator) {len(inL)} | span(numerator) {len(inN)} | span(both) {len(inB)} | linear in syndromes {len(inS)}')
