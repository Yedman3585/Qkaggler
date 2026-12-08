# Chemistry loader calibration: public 3,304 Toffolis a pass is the best compiler we can see

**Verdict:** none of the loader compilers we hold reaches the public loaders.  ThemBones' public
compiler prices the public words at 3,621 a pass (+9.6%), their full port pipeline shipped 3,468
(+5.0%), the milestone circuits are 3,414 (+3.3%).  The public 3,304 is the frontier.

## Scoring sensitivity (corrects an earlier estimate in chat)

Public chemistry: `T = 13,108 = 6,500 (formula part) + 2 x 3,304 (loaders)`, `Q = 405`.

* -100 Toffolis a pass: T -200, chemistry +1.55%, overall +0.51% (about +0.17 points).
* 3,304 -> 2,700 a pass (-18%): overall 33.62 -> 34.72, **not 35**.
* 35 from 33.62 by loaders alone needs about 1,630 a pass (-50%): not realistic.

## Measurements

Tables: public 33.40 `4f814bfe` and milestone `32.86114`.  The milestone words equal ThemBones'
`chem/table/asm_words.npz` exactly.  The public table is the same table with 3,220 of 91,425
words changed (831 rows; none in batch 0).

| Compiler / circuits | Words | Toffolis a pass |
| --- | --- | ---: |
| ThemBones `chem_loaders_compile.price_table`, effort 2, `BROT=7` | public | 3,621 |
| same | milestone | 3,620 |
| ThemBones port chain (their record `c4_t11r10ag2caa_g_SOURCE.txt`) | their table | 3,468 |
| milestone shipped circuits | milestone | 3,414 |
| public shipped circuits | public | **3,304** |

The simple compiler gives the same price for both tables, so it cannot see what the public word
changes buy.

### Where the public circuits win (static Toffoli counts, `kickmix` op statistics)

Each Toffoli is either a cached monomial of the address (target on an ancilla, erased by HMR) or a
product written into the word wires.

| Circuits | Public caches + products | Milestone caches + products |
| --- | --- | --- |
| k0, k1, k5, k7, k11 (30 generic outputs) | 144-147 + 96-98 = 240-245 | 145-148 + 97-99 = 242-247 |
| other 10 (23-24 generic outputs) | 82 + 123-131 = 205-213 | 74 + 142-149 = 216-223 |
| total | 1,543 + 1,761 = 3,304 | 1,468 + 1,946 = 3,414 |

In the 10 cheaper circuits the public loaders fill the 128-qubit cap (milestone uses 120).  The 8
extra qubits hold 16-26 cached monomials of degree 3 or more, which cut 17-19 products a circuit.
The five 30-output circuits are almost unchanged and still cost about 30 more each than the
others.

## What is left on the loader side

* Turning k1, k5, k7, k11 into 24-output circuits would save about 30 each, roughly 120 a pass
  (+0.6% overall).  The relations behind 24 outputs are not single bits: every delta bit depends on
  both address halves, and `bit6 xor bit5` is a function of the low half in every word (5 carriers
  per circuit).  They are probably linear relations from coded rounding, which costs error budget,
  and the public table sits at error_2 = 20.000 mHa.
* ThemBones' `chem_loaders_gauge.py` hard-codes 8-bit words (`^ 0x80`, `& 0xFF`).  For b7 it needs
  `^ 0x40` and `& 0x7F` before any use.
