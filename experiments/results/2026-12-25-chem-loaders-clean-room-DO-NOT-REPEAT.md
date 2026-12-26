# 25 December: chemistry loaders from a clean room (isolated agent) — stage 1 not passed (не повторять без новой идеи)

An isolated agent (`C:\Users\user\Desktop\cr_loaders`, only the official files and the fixed words of set A',
npz `5c13661a`; no public loaders or compilers, no closed notes) tried to compile ANGLE_k families for those words
below the plank P = 3,217 Toffolis per pass (J 5, score 243,995,920).  Log and probes: `cr_loaders/work/README.md`,
`cr_loaders/tools/*.py`; the official reference QROM (J 5) passes in `~/cr_load/ref5/` (P 18,255, 814.8M).

**Verdict:** nothing constructible beats the plank; best exact construction ≈ 289M; the agent's own lower bound for
its model is 227.3M (P ≥ 2,776), the plank is 1.159× above it.

| construction (J 5, Q 405) | P per circuit (random / structured / k = 0 deltas) | P | score | dies on |
| --- | --- | ---: | ---: | --- |
| reference QROM | 1,217 | 18,255 | 814.8M (PASS) | N − 1 ANDs |
| QROAM λ = 2 | ~640–710 | ~10,100 | ~506M | width: λ·30 ≤ 82 |
| bilinear, full bases h77 × l16 (exact count) | 320 / 280 / ~322 | ~4,402 | ~289M | bases alone 80 ANDs + 8 products per random bit |
| the same at its counting bound | ≥ 239 / ≥ 216 / ≥ 239 | ≥ 3,355 | ≥ 249M | bound already above the plank |
| other splits 39×32, 20×64 | ≥ 276, ≥ 265 | | | 153×8 does not fit (144 + 4 > 82) |
| J = 3, 4, 6, 10 | | | ≈ 251M, 249M, 256M, 274M | J = 5 is the best |

**Structure of the public words (found from the data; it explains the plank's cost levels):**
* In deltas k = 2, 3, 4, 6, 8, 9, 10, 12, 13, 14 the low bit of every word is exactly separable,
  p_j(a & 15) ⊕ q_j(a >> 4) (0 misses on addresses 0..1215); in k = 1, 5, 7, 11 and in k = 0 it is random.
  The separability breaks at the word segments {5..24}, {25..34}, {35..54}, {55..74}.
* In every delta k ≥ 1, bit 6 ≡ bit 5 (a free CX).  The k = 0 flags are single monomials of address bits.
* Bits 1–5 look random (ANF ~512 terms, full-rank slices).
* Plank cost: structured deltas 199–205, random 238–239, k = 0 243, i.e. ≈ 7.8 Toffolis per random output bit and
  ≈ 0–1 per separable bit.  This is the planted-relation discount that a fresh table loses (12-23).

**Lever outside the loader (not tried):** planting the separable low bit also in deltas k = 1, 5, 7, 11 would save
≈ 150 Toffolis per pass (P ≈ 3,065, ≈ 238M, about +0.27 overall) with the public compilers, but it changes the
words: the rounding must keep error_1 and error_2 ≤ 20 mHa (now 1e-8 mHa below) after a weight refit, and the
changed circuits must be recompiled by a compiler that exploits separable bits.

**Screen of that lever against the registry:** it is the public's own lb = 3 → lb = 4 conversion (their
DISCOVERY_REPORT, 12-23 note): the five lb = 3 batches are exactly k = 0, 1, 5, 7, 11, and converting k = 11 to 199
needs a rank compression that costs **+10 mHa** against a margin of 1e-8 mHa.  So on the fixed public words it is
closed; it is open only inside a new fit that plants the structure from the start (CR-CHEM was told so).
