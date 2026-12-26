"""Clean-slate DQI paper gate (20.12.2026).

The cost model is open to challenge; the verifier formulas are fact.
  * K = GF(2^12) product: 42 T.  K inversion: 56.  GF(2^24) product: 99.  K x GF(2^24): 70.
    GF(2^24) division: 254 (the measured 241-267 range).
  * Polynomial product of lengths a and b over K: rank a + b - 1 (evaluation and interpolation, |K| = 4096).
  * Addition, squaring, Frobenius and constant multiplication are free.  Erasing a product by HMR is free
    (Clifford fixup).  Erasing a division output by HMR is deferred, or costs about 43.
  * Score is R * Q^2 * T with Q = 840 + w.  Scan: 4023 positions x 11 T.

Reference (our notes, no traces opened): T = 316,059 at w = 60.
Stage costs: extractor 58.6k / 65.9k, synthesis 27.8k / 36.9k, converter 37.0k / 37.3k (forward / return),
scan 44.25k, other 8.3k.
Run: python gate.py
"""
import math

K, INV, P24, KP24, DIV24 = 42, 56, 99, 70, 254
SCAN = 4023 * 11
T_REF = 316_059
ST = dict(ext_f=58_600, syn_f=27_800, conv_f=37_000, conv_b=37_300, syn_b=36_900, ext_b=65_900)
OTHER = T_REF - SCAN - sum(ST.values())
GOLD = 286_600 / T_REF          # gold now, at w = 60
F352 = 276_000 / T_REF          # forecast 35.2, at w = 60


def bound(w, f=GOLD):
    """Largest T that still beats the boundary at Q = 840 + w."""
    return T_REF * (900 / (840 + w)) ** 2 * f


def decode_budget(w, f=GOLD, scan=SCAN):
    return bound(w, f) - scan - OTHER


def kvals_to_w(kv):
    """Live K-values above the 70 that fit in the S register -> workspace qubits."""
    return max(0, (kv - 70) * 12)


rows = []


def gate(name, differs, w, T, why):
    b = bound(w)
    ok = T <= b
    rows.append((name, w, T, b, bound(w, F352), ok, differs, why))


# ---------------------------------------------------------------- decoding families
# E: Sugiyama/Euclid on (M, T) in coefficient form; zeroed top slots recycled for the quotients.
#    After step k >= 1 the state that the remaining quotients need is (r_k, r_{k+1}), each truncated to
#    70 - 2k coefficients, plus 2k quotient values.
peakE = max(2 * (70 - 2 * k) + 2 * k for k in range(1, 36))
gate("E  Euclid, coefficient form, slot recycling",
     "BM closure stored S + sigma + tau; here truncated remainder pairs, no S",
     kvals_to_w(peakE), float("nan"),
     f"peak {peakE} K-values at k=1 (r_0 = M is classical only at k = 0)")

# C: keep S intact and carry convergents (a_k, b_k): r_k = a_k S + b_k M.
peakC = max(70 + 2 * k for k in range(36))
gate("C  Euclid in convergent form (S kept)",
     "nothing is overwritten; remainders are recomputed from S on demand",
     kvals_to_w(peakC), float("nan"), f"peak 70 + 2k = {peakC} K-values at k = 35")

# N: normalized Laurent CF at infinity: R_k is known to n_k = 70 - 2k terms; R_{k+1} = 1/R_k - q.
#    The m-th coefficient of a series inverse is a length-m convolution.  The return is at least the same.
prodN = sum(n * (n - 1) // 2 for n in range(2, 69, 2))
TN = 2 * prodN * K + SCAN + OTHER
gate("N  normalized series CF (info-tight, no nodes)",
     "single point, no projective pairs, no conversions",
     12, TN, f"series inversions: {prodN:,} K-products one way")

# L: lazy nodal CF.  Unconsumed double nodes keep their original affine data (r0, r1), so storage is tight
#    and there are no conversions.  Node i is consumed after 2i quotients: in-place projective Horner over the
#    local ring K[x]/q^2 (4 K-values per coordinate), product P x D = (len 2) x (len 4) -> rank 5.
#    The scale is erased by HMR and recomputed on return: forward h, return 2h node-steps.
c_ns_L = 5 * K
steps_L = sum(3 * 2 * i for i in range(17))
div_L = 17 * 2 * 2 * DIV24             # local-ring normalization, forward and return
T_L_ext = steps_L * c_ns_L + div_L
T_L = T_L_ext + sum(ST[s] for s in ("syn_f", "syn_b", "conv_f", "conv_b")) + SCAN + OTHER
gate("L  lazy nodal CF (no eager updates)",
     "the frontier updates every live node at every step; here only at consumption",
     60, T_L, f"extractor {T_L_ext:,.0f} vs 124.5k eager ({steps_L} node-steps x {c_ns_L})")

# G: lazy nodal CF with the global convergent matrix in coefficient form (no Horner per node).
peakG = 70 + 2 * 35
gate("G  lazy with a global convergent matrix",
     "consumption is O(1) products per node, but 4 polynomials are stored instead of the quotients",
     kvals_to_w(peakG), float("nan"), "4 convergents need 4m coefficients against 2m quotients: +2m")

# F: node charts that would remove the conversions.
gate("F1 simple quadratic nodes, projective (N, D)",
     "no derivative data, so the frontier's scale trick is not needed",
     kvals_to_w(70 + 70), float("nan"), "35 nodes x 48 bits against 24 bits of information each")
gate("F2 three coordinates (N0, D0, W) per double node",
     "Option 2 of 12-11 (closed), listed for completeness",
     60 + 13 * 24, float("nan"), "+24 bits for each of the 13 live nodes")
# F3: partial numerator q = x^2 (q' = 0) makes W' = q0 W + (qP)' D0^2.  The extra term vanishes only for
#     P' = b = 0, but f - P must vanish to order 2 at the node: a constant P kills order 1 only.
gate("F3 Wronskian-covariant CF (q' = 0, P' = 0)",
     "the chart is kept by the update, so no division at all",
     60, float("nan"), "contradiction: f - P = O(x^2) needs b = f'(node) != 0")

# ---------------------------------------------------------------- phase removal
# P1: no Forney preimage.  W = x u^2 + v^2 from the half-Euclid (u A + v B = 1); deg <= 33 < 35, so it is
#     free from (u, v).  Bilinear scan Tr(beta Omega W): +12 per position.  Live: Lambda, Omega, u, v.
gate("P1 bilinear scan, W = x u^2 + v^2 (no preimage)",
     "Gu et al. pay 23 per position; here W comes free from the cofactors",
     kvals_to_w(35 + 35 + 34), float("nan"), "Lambda + Omega + (u, v) = 104 K-values")

# P2: phase as a residue sum: a random beta (modulo the 70-dim gauge) as a rational h/V with K poles,
#     one division per pole.
Kpoles = math.ceil((4025 - 70) / 2)
gate("P2 residue phase, rational beta",
     "no zero test at all; residues of beta * R at the poles of beta",
     60, Kpoles * DIV24 + OTHER, f">= {Kpoles} poles x {DIV24} T")

# P3: frequency domain: extend the syndromes by the LFSR of Lambda (35 products each).
gate("P3 frequency domain, LFSR extension",
     "Chien is replaced by its Fourier dual",
     60, 4025 * 35 * K, "4,025 syndromes x 35 K-products")

# P4: out-of-place Y = Omega * W mod Lambda: product rank 68, Newton reciprocal of rev(Lambda) about 4 x 64,
#     quotient 67, Q * Lambda 69.
prodP4 = 68 + 4 * 64 + 67 + 69
gate("P4 converter as an out-of-place modular product",
     "rank-(2n-1) products instead of Euclid steps",
     kvals_to_w(70 + 68), float("nan"),
     f"{prodP4} K-products = {prodP4 * K:,} T one way, but 68 K-values of workspace")

# P4 assumed W = x u^2 + v^2 given.  (u, v) come from the extended Euclid on (B, A), deg <= 17 (correction of 20.12).
#   Remainders in place, step with remainder degree d = 16..0: d + 1 (update) + 3 (quotient a, b) products and
#   2 inversions (1/lc and its erasure).  Cofactors: one squared recursion W_{k+1} = W_{k-1} + q_k^2 W_k
#   (deg W_k ~ 2k, rank 2k + 2) -- the same 340 as two separate cofactors, so it is not cheaper.
uv_prod = sum(d + 4 for d in range(17)) + sum(2 * k + 2 for k in range(1, 18))
uv_T = uv_prod * K + 2 * 17 * INV
uv_user_T = 300 * K + 17 * INV                     # the user's rough estimate
conv_floor = (prodP4 * K + uv_user_T, prodP4 * K + uv_T)
gate("P4+ out-of-place converter incl. (u, v)",
     "honest floor: W is not free",
     kvals_to_w(70 + 68), float("nan"),
     f"(u,v) {uv_prod} prod + 34 inv = {uv_T:,} T (user est. {uv_user_T:,}); converter floor "
     f"{conv_floor[0]:,}..{conv_floor[1]:,} vs 37,000 one way")

# P5: extra gauge dimension S_0 = sum e_j via R(0) = Omega(0)/Lambda(0).
gate("P5 gauge + S_0 (one more zeroed position)",
     "gauge beyond the 70 syndromes",
     60, T_REF + 2 * (INV + K) - 11 * 6, "costs 2 K-divisions (196), saves <= 66")


def fmt(x):
    return "    -    " if x != x else f"{x:>9,.0f}"


print(f"OTHER = {OTHER:,}  SCAN = {SCAN:,}  decode budget at w=60: gold {decode_budget(60):,.0f}, "
      f"forecast {decode_budget(60, F352):,.0f} (frontier decode round trip {sum(ST.values()):,})")
print(f"{'scheme':<48} {'w':>5} {'T':>9} {'gold':>9} {'f35.2':>9}  ok")
for r in rows:
    print(f"{r[0]:<48} {r[1]:>5} {fmt(r[2])} {fmt(r[3])} {fmt(r[4])}  {'YES' if r[5] else 'no'}   {r[7]}")

# Price of width: T-equivalent of one qubit at Q = 900, against what extra width buys.
per_q = T_REF * (1 - (900 / 901) ** 2)
print(f"\none qubit at Q=900 is worth {per_q:,.0f} T")
for name, saved, qubits in (("conversions removed (F2)", 48_000, 312),
                            ("out-of-place converter (P4)", 74_300 - 2 * prodP4 * K, 68 * 12)):
    print(f"  {name:<30} buys {saved / qubits:6.0f} T per extra qubit (needs > {per_q:,.0f})")
