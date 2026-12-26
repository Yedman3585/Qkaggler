# 21 December: invsqrt, the 2^k scale (normalization tax). Decomposition, 8 mechanisms, a corrected baseline

## The question

Can the k-scale be handled for less than 3 k wires plus ~265 Toffoli? (The ~265 premise is corrected below to
160–185 measured.)

* Reference: Q 36, C 1,668.8, Q·C 60,076.
* Gold: Q·C ≤ 54,470.
* One wire = 46 Toffoli.

## Files

Scripts are in `scratch/overnight_1221/`:

* `k_info.py` — information and per-phase floors;
* `k_scale_gate.py` — mechanism gate;
* `k_norm_flags.py` — the passing mechanism, checked exactly.

All checks run exactly on the 3,133,452 x.

## Verdict

* **Correction of the premise.** The tax "NORM 89 + 80" came from the A1 ledger, which models our own NORM (zero
  tests plus CSWAP shifts). It is not the reference circuit.
* Measured on the reference (`prof36.npz`, `ops_numbered.txt`):

  | region | ops | Toffoli |
  | --- | --- | ---: |
  | NORM forward | 0–870: 32 CCX + 14 CSWAP; flags are final at op 870 | 46.0 |
  | un-NORM | 34,700–end; the flags are touched again only from 34,700 | 38.5 |
  | whole END | 9,110–11,700, including what feeds the 33 rotations | 114.5 |

* The k-part of END: gates controlled by the flag wires q28, q32 and q33 account for 77 Toffoli. With the explicit
  k3 wire q20, whose role changes during END, it is ≤ 100.
* So the real tax is ≈ 85 + 77..100 ≈ 160–185 Toffoli plus 3 k wires, not ~265.
* A k-free architecture would give at most C ≈ 1,484–1,509 at Q 33, i.e. Q·C ≈ 49,000–49,800 (+2.2…+2.4, not +3.0).
* No mechanism removes a k wire, and none beats the reference tax.
* M6' only improves our own NORM model: 169 → 151 round trip against the reference's 84.5.

## 1. Decomposition (`k_info.py`)

### Information

* k is needed in four places:
  * NORM: create the flags and shift by 2k;
  * MAIN: k is not used, but must survive;
  * END: route the word by k;
  * the mirror: unshift and erase.
* H(k | m) is 0.557 bits on average and log2 11 = 3.46 bits at worst. 43.8% of x share their m with another class.

### Pairs (m, k) that do not fit the flag labels

| flags | pairs to park |
| ---: | ---: |
| 0 | 783,363 |
| 1 | 195,840 |
| 2 | 12,240 |
| 3 | 47 |

With 3 flags the 47 pairs are x < 64, covered by the frontier's k3 parking.

### Free states of the m register

* Top pattern 00: 1,048,576 states.
* Inside [2^20, 2^22): 795,639 states (m > XMAX with m ≢ 0 mod 4).
* So space is not the obstacle. MAIN computes W only for the m it sees, and every stored state of MAIN is a function
  of m.

### Floors per phase

| phase | bound | measured reference |
| --- | --- | --- |
| NORM shifts | **not a floor:** destination count [11, 11, 10, 10, …, 1, 1] gives 58 CSWAP only if every controlled gate moves one data bit | NORM forward incl. flags = 46.0: shift ≈ 26–28 |
| END routing | same argument, 48 each way: **not a floor** either | whole END 114.5, incl. 12 CSWAP |
| NORM flags, forward | ≥ 17 (multiplicative complexity: z10 = k3·k1·¬k0 needs 19 ANDs) | 18-CCX pair chain (9 pairs) |

* The reference beats the destination count. Its NORM is a thermometer chain over bit pairs (2 CCX a pair, temps
  erased by HMR), and most of the movement is CX plus SWAP relabelling. Only 14 CSWAP and 14 more CCX are used.
* The real slack in the shifts is therefore unknown. There is no valid floor yet.

## 2. Mechanisms (`k_scale_gate.py`)

| mechanism | Q | C | Q·C | exact contradiction |
| --- | ---: | ---: | ---: | --- |
| M1 one-hot head 2^k in a stored-quotient division | 44 | 1,677 | 73,779 | Fixed angles need the quotient at absolute positions k..k+24: a 35-wire register instead of 24. Un-NORM from a one-hot head costs 110 CSWAP instead of 58. |
| M2 k in the 2k zero LSBs of m, class 0 by one flag | 38 | 1,669 | 63,414 | The code is injective, but the quotient overwrites every dividend wire. W0–W3 carry 4.0 bits in every class k = 2..6, so at END the code needs 4 fresh wires. |
| M3 separate path for small x | 35 / 36 | 17,959 / 1,731 | 628k / 62.3k | Dropping one flag needs K ≤ 4, i.e. 16,383 distinct 25-bit words: QROM ≥ N − 1. K = 8 saves no wire. |
| M4 2^k on the phase side (one-hot copies, MUX per slot, thermometer angles) | 37–43 | 1,883–3,618 | 70k–156k | The bilinear phase Σ e_k W_t 2^(t+k−35) has 275 (bit, class) terms in 33 slots. Each variant costs ≥ 275 ANDs or ≥ 330 MUX gates, against 77–100 for the reference's flag-controlled END. |
| M5 recompute k from live data | — | — | — | The MAIN state is a function of m. 43.8% of x share m, at worst 11 classes. |
| M6' NORM flags: z4 reuse + joint k2/k3 erase | 36 | 1,735.3 | 62,471 | Against our own model it gives −13 (section 3). Against the reference NORM (46.0 + 38.5) it is 77 + 74, i.e. +66. |
| M7 interleaved word, so the un-NORM network routes it | 36 | 1,689 | 60,797 | A 2k shift of 22 wires costs 58 CSWAP against 48, and un-NORM is still needed. |
| M8 word absorbs k0 (base-16 NORM) | 37 | 1,666 | 61,623 | This is family S1 of 12-20: −1 flag, +1 root bit, +1 word bit, +1 MAIN row. |

Seeds from the brief (A1 window, low zeros, small-x path, phase side, recompute, cheaper NORM) map to M1, M2, M3,
M4, M5 and M6'.

## 3. M6' (`k_norm_flags.py`)

### Forward: 19 instead of 26

* k3 = AND of the top 16 bits, built as a chain of 4-bit blocks.
* z4 (top 8 bits zero) is an intermediate of that chain and stays as the k2 wire. k2 = z4 ⊕ k3 is one CNOT.
* Checked on all x: this equals the k2 test on the shifted register, so the 7-Toffoli test is gone.
* k1 and k0 are tested on the shifted register as before (3 + 1).

### Mirror: 16 instead of 22

* Unshift by 2, erase k0 (CZ, 0).
* Unshift by 4, erase k1 (AND-4 phase, 2).
* Unshift by 8 and by 16.
* Erase k2 and k3 together on the restored x with the phase (−1)^(a·z4 + (a⊕b)·z8): z4 into a temp (7), Z^a, then
  the AND-9 phase of z8 (7).
* Checked on all x: m, k and x are exact. Every MBU fix-up matches for all four measurement outcomes.

### Not built

* M6' beats only our own model of NORM (26 + 22 tests plus 58 + 58 CSWAP), not the reference.
* The reference's pair chain already computes every z_j for 2 CCX a pair.
* Any further NORM work has to be priced against 46.0 forward and 38.5 back.

## Do not repeat

* Parking k inside m: in the low zeros, in free states, or by perturbing the root/remainder. Any variant needs the
  code to survive MAIN, and every MAIN wire holds data by END.
* Phase-side multiplexing of the 2^k scale: any decomposition of 2^k, copies, one-hot, MUX.
* Recomputing k from MAIN data.
* Separate paths for small x.
* Interleaved layouts that share the NORM and END shifters.

## Reopen only for

* An architecture whose stored MAIN state is not a function of the normalized m alone.
* Or a MAIN that is shift-covariant (works on x·4^j for all j at once) with no loss of precision. Note that "k-free
  arithmetic on raw x" is already closed.

## Reserve, same night: family P mod 1 and three new families

### Family P with wrap mod 1 (`pp_wrap_bound.py`)

* The bound is rigorous. An integer function n has Walsh coefficients in 2^−nb·Z, so the tail is at least
  Σ dist(f^(S), 2^−nb·Z)².
* The bound still holds when angles in (1/8)Z (Clifford+T) are free: use the grid 2^−nb/8.
* On x ∈ [2^20, 2^21) this gives **722** fine rotations; the real-valued bound was 723.
* 722 > 337, the gold budget at Q 22. Wrapping does not help, and family P is closed mod 1.

### Three new families (`fam_reserve_gate.py`, exact widths on all 2^21·1.5 normalized m)

| family | contradiction |
| --- | --- |
| R1 digit recurrence for m^−1/2 without a divisor | The residual R < 2^47 and z = mY < 2^46 live together with m: Q ≥ 115, ≥ 139 Toffoli per digit, Q·C ≥ 871k. |
| R2 multiplicative normalization (CORDIC-like) | In-place shift-adds are reversible only with 950 garbage bits or 50 guard bits. The phase is y itself, not additive in the digits, so y needs a register and one shift-add per digit. ≥ 104 Toffoli per digit, C ≥ 5,671. |
| R3 log domain | 2^(−L/2) is a product over the bits of L, not a sum of rotations. k comes back as the factor 2^k on the phase. log and exp are two 25-bit evaluations, each ≥ MAIN. |
