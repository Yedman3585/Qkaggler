# 25 December: DQI decoder from a clean room (isolated agent) — stage 1 not passed (не повторять без новой идеи)

An isolated agent (`C:\Users\user\Desktop\cr_dqi`, only the official files, kickmix and dqisim; no public decoders,
no closed notes) designed decoders against the plank R·Q²·T = 304.5e9 (Q 900, T 315,573.6).  Log and scripts:
`cr_dqi/work/README.md`, `cr_dqi/work/scripts/{mul42,kmgadgets,prim_costs}.py`.

**Verdict:** best own architecture ≈ 5.4e11 on paper (1.8× the plank), no candidate.

| architecture (multiplier M = 42) | Q | T | R·Q²·T | dies on |
| --- | ---: | --- | ---: | --- |
| EEA Proos–Zalka, two rows, + inversion per position | ≈ 1,750 | KES 2×≈200k, phase ≈ 370k | ≈ 2.8e12 | two rows ≈ 142 coefficients |
| the same + (Λ')⁻¹ = a² + x·b² + trilinear phase | ≈ 2,150 | KES 2×200k, a, b 2×25k, phase 94k | ≈ 3e12 | width |
| compact KES + 23 Toffolis per position | ≈ 1,310 | KES 2×106k, phase 94k | ≈ 0.6e12 | Λ, Ω, a, b live together = 104 coefficients |
| compact KES + P = Ω/Λ' mod Λ + 11 per position | peak ≈ 1,700 | KES 2×106k, P 2×≈100k, phase 45k | ≈ 1.5e12 | P is a modular product, ≥ 104 coefficients at the peak |
| compact KES + tower inversion at every position | 900 | KES 2×106k, phase 4095·86 ≈ 352k | ≈ 0.54e12 | phase T |

(The "compact KES" rows assume a key-equation solver in ~70 live coefficients that the agent priced by BM
multiplication counts but did not build.)

* Its contradiction: at Q ≈ 900 at most ~75 coefficients can be live; a phase below ~25 Toffolis per position
  needs either P (a modular division, ≥ 2,400 products per direction, peak ≥ 104 coefficients) or three
  polynomials Λ, Ω, (Λ')⁻¹ (104 coefficients); otherwise an inversion per position costs ≥ 86 × 4095 ≈ 350k.
  All reversible EEA/BM/RiBM forms it knew hold two rows (≈ 140 coefficients).
* **Everything it found is already in the public decoder** (registry): GF(2^12) multiplication at 42 Toffolis by
  the GF(8)[y] tower with Toom–Cook in 7 points (public: 42 T, 12-23 note; rank 41 searched and closed 12-12);
  the 11-Toffoli zero test (public scan: 11 per position, 12-11 note); (Λ')⁻¹ from a half-degree Euclid on the
  even/odd parts (the public converter does the same, 12-11 note); the bilinear scan with Λ + Ω + (u, v) = 104
  values (closed for width, 12-20 note).  Its suggestion to put mul42 into the plank gains nothing.
* What the plank has and the clean room did not rediscover: the in-place key-equation solver on the 840-qubit
  syndrome register (the converter that outputs the monic locator and the Forney preimage, so that the scan is
  linear).  Beating the plank needs a cheaper version of that, which the 12-09/12-11/12-20 notes did not find.
