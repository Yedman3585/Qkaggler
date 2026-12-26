# 20 December: invsqrt normalisation tax, eight mechanisms for the 2^k scale (do not repeat)

Question (user, 20.12): is there a mechanism for the 2^{-k} scale cheaper than the stored-word family's tax?  That
tax is ~265 Toffoli (NORM 89 + 80, END routing ~96) plus 3 k wires alive through MAIN.  Partial targets also count:
* −1 k wire pays off at ≤ +46 Toffoli;
* −3 wires at equal C give +1.0;
* halving the tax at Q 36 gives +0.9.

**Verdict: no mechanism passes; the best one gains +0.03.**  Script: `scratch/clean_invsqrt/norm_tax_gate.py`
(prices in its header).

| mechanism | how it differs | ΔQ | ΔC | Q·C | Δ overall | exact contradiction |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| S1 coarse base 16 (6 classes) | 2 flags; one NORM and one END stage fewer | +2 | +39 | 64,950 | −0.85 | the mantissa range is 16x: word +2, root +1, 2 more digits |
| S2 fine base 2 (22 classes) | m keeps its top bit implicit | 0 | +516 | 78,703 | −2.89 | odd j needs √2·2^-p angles: 66 more rotations |
| S3 k parked in the 2k zero LSBs of m | parks in zero bits, not in the top pattern | +3 | 0 | 65,138 | −0.89 | MAIN writes quotient digits 19..22 into those wires; evicting needs 4 fresh wires |
| S4 one-hot k, multiplexed phase | no CSWAP routing | +2 | +213 | 71,575 | −1.90 | 275 ANDs against routing 96, and 11 one-hot wires at END |
| S5 thermometer, 2^k = 1 + Σ_j [k ≥ j]·2^(j−1) | additive in the flags | +7 | +1,949 | 155,645 | −9.14 | the terms are summed, not XORed: 250 separate rotations |
| S6 circular (mod 25) absolute word | 2-way angle choice per wire | 0 | +82 | 63,073 | −0.53 | the normalised word still needs a cyclic rotation by k, which is the routing again |
| S7 HMR erase of the k flags at the end | phase fixup instead of recompute | 0 | −4 | 59,983 | +0.03 | the fixup is the same AND tree |
| S8 early phase 2^k·W0(s) from the root | part of the phase before MAIN | 0 | +237 | 68,659 | −1.46 | 2^k·δ still needs k at END |

## Why the tax sits on its floor (within "normalise + stored word")

**k wires.**
* 11 classes share each m, so log2 11 = 3.46 bits must survive from NORM to END.  Nothing in the MAIN state
  determines k.
* There is no parking that the arithmetic leaves alone:
  * every word wire is significant for every class (relative tolerance 2^-24);
  * the dividend LSBs become quotient digits (S3);
  * the root and the carries are busy on every row.
* The only free pattern, m's top 00, is already used by the frontier for k3.
* The MAIN state does have unused patterns for k ≥ 1, but only as sparse sets of W values.  No cheap encoding
  in them is known.

**Routing.**
* The phase needs absolute bit positions, the word is relative, and the angle 2^(k−11−t) is multiplicative in the
  k bits.
* Additive splittings (S4 one-hot, S5 thermometer) need classes × bits ANDs or rotations.  The 4-stage log
  shifter (~25 CSWAP per stage) is the cheapest of them.

**NORM.**
* It is 58 CSWAP each way plus the zero tests (26 forward, 22 back), and the unshift moves data.
* Only the flag uncompute can change, by −4 (S7).

**Dynamic range is the lever that does not pay.**
* Every way of trading classes for mantissa range (S1, S2) costs more wires or rotations than the flags and stages
  it saves.

## Reopen only with
* an arithmetic whose state leaves ≥ 1 wire idle for every class through MAIN; or
* a phase stage that consumes a relative word without a k-dependent permutation.  A 2-way choice is enough only
  if the word arrives in circular layout without a barrel rotation.
