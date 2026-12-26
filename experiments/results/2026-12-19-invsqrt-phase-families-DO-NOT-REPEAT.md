# 19 December: invsqrt, four clean-slate families for the phase — none passes the paper gate (не повторять)

Question (user, 19 December): gold needs invsqrt Q·C ≤ 54,470 now (Q 33 at C ≤ 1,651, Q 32 at C ≤ 1,702) and
about 52,450 at the end, with DQI and chemistry at the public level.  Propose at least three fundamentally
different ways to compute the phase, gate each on paper, prototype only a passing one.
**Verdict: no family passes; no prototype was built.**  Scripts and details: `scratch/clean_invsqrt/` (README,
"Цикл 4"; `fam_phasepoly.py`, `fam_pp_intervals.py`, `fam_table_newton.py`).

| family | Q | C (lower bound) | Q·C | exact contradiction |
| --- | ---: | ---: | ---: | --- |
| P: rotations on parities of the x bits only (0 Toffoli, 0 ancillas) | 22 | ≥ 723 rotations ≈ 5,314 | ≥ 116,900 | budget at Q = 22 is 337 rotations |
| T: QROM coefficients on 2^h segments + Horner of degree d | ≥ 72 | ≥ 1,244 | ≥ 89,600 | 22 x + 3 k + 26-bit accumulator + one operand |
| N: Newton / Goldschmidt from a seed table | ≥ 77 | ≥ 1,465 | ≥ 130,000 | y, y² and the correction live together |
| S: networks of streams with a one-hot head (A1/A2 generalised) | ≥ 46 | — | — | data enter only through divisors |
| W: stored word, in-place quadratic division, own design at 33 wires | 33 | ≥ ~1,830 | ≥ 60,400 | three wire cuts priced at ≥ +161 |

## The bounds

* **P.** Each dyadic interval x in [2^j, 2^(j+1)) is a subcube of the input with no free values.  Any
  parity-rotation circuit restricts to it with no more terms, so Parseval gives a true lower bound per interval.
  The largest is j = 20: **723** terms.  Keeping the top N coefficients meets the sup tolerance only at N ≈
  2,000–2,900.  The bound is for real-valued phases; a wrap-around (mod 1) construction is not excluded in
  principle, but none is known.  The earlier count of 2,687 for all of class 0 was inflated by a kink in the fill
  of the free values and is not a bound.
* **T.** At tolerance 2^-26 the segment bits are h = 13, 9, 6, 5 for degrees d = 1, 2, 3, 4.  Loading one
  coefficient at a time (QROM again per Horner step) gives the narrowest variant: Q ≥ 72, C ≥ 1,244.
* **N.** Two steps from a 7-bit seed or three from a 4-bit one.  The forward products alone are ≥ 1,050.
* **S.** In a stream the scale 2^k multiplies only the head (window r_0 = 2^k).  Data fed as a dividend arrive without
  2^k, and aligning them costs wires (A2: 38–49).  So in a stream network the data can enter only through divisors,
  and the phase is a sum Σ c_i 2^k / V_i(x).  Telling apart the 2^21.6 inputs of class 0 needs Σ|V_i| ≥ 21.6 bits of
  divisor, with each window as wide as its divisor and ~35 rotations per stream.  A divisor more precise than the
  root (V_2 ≈ c / R_1) needs a division of the same difficulty.
* **W.** The MAIN width is word register 24 + root 7 + k flags 3 + carries 2 = 36.  Prices of the three cuts from
  earlier notes:
  * carries 2 → 1: Cuccaro-like cells, about +150;
  * root m = 7 → 6: −20…+118 (12 December);
  * one k flag: there is no parking site.  Class 0 occupies every state of m except the top pattern 00, and the low
    bits of m are significant for class 0 (the LSB is worth 2^-23…2^-21 against a tolerance of 2^-24).
  The sum is at least +161, so C ≥ 1,831.

## What this leaves

* Every family that reaches 2^-24 cheaply normalises x.  Normalisation forward and back plus the END routing cost
  about 265 Toffolis and 3 wires.  A k-free arithmetic would give about Q 33 at C ≈ 1,405 (Q·C ≈ 46,400).  The
  k-free options found so far fail:
  * the root r = isqrt(x) on raw x leaves δ = R/r² up to 2/r, so the series diverges for small x;
  * an absolute (k-aligned) word needs 35 wires instead of 24.
* Reopen only with a new mechanism for the k scale that costs fewer than 3 wires and about 265 Toffolis, or with a
  division whose width is below 24 + 7.

## Why the frontier family sits on its own floor at 36

* **Word: 24 wires.**  The tolerance is 1–2 units of 2^(k−35), so the word needs its LSB at 2^(k−35), that is 25
  significant bits with the top one implicit.
* **k: 3 wires.**  For x' = 4x the normalised m is the same, so the END state must carry k explicitly.  Up to 11
  classes share one m, which is log2 11 = 3.46 bits.  The frontier uses 3 flags plus parking for k3 (only x < 64),
  which is already this floor.
* **Root: 7 stored bits for ε = 2^−7.**  An odd divisor D = 2s + 1 with implicit top and bottom bits gives the same
  precision only at n = 9, i.e. again 7 stored bits.  m = 6 is closed by gate A1 (12 December).
* **Carries: 2.**  One carry costs about +150.
* Hence 24 + 7 + 3 + 2 = 36.  Each cut has a price ≥ 0 at equal precision, and gold at 33 needs C ≤ frontier − 19.
  With DQI and chemistry at the public level, invsqrt gold needs a family outside "normalise + stored word", and
  P, T, N and S above are closed.
