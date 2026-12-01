# Exact-word loader sweep — no parameter variant beats milestone

Input: the immutable public milestone b7 table (1,219 rows).  Before circuit
generation, the table was converted to signed Givens gauge and proven
equivalent: the minimum absolute decoded-vector overlap was
`0.9999999999999997`, and all five physical metrics changed only by floating
point noise.  Every candidate therefore has identical chemistry:

`error_1=19.995851 mHa`, `error_2=19.999800 mHa`, and
`lambda_eff=46.923700`.

The reference control passed the official 1-shot screen at 253,286,627
(T=13,328, Q=405).  No candidate beat that gate, so none was promoted to a
64-shot verification.

| Builder / parameters | Official 1-shot cost | T | Q | ANGLE T | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| milestone reference | 253,286,627 | 13,328 | 405 | 6,828 | incumbent |
| Tensor, J=5, lowbits=4, seed=0 | 281,032,611 | 14,788 | 405 | 8,288 | 10.95% worse |
| Tensor, J=5, lowbits=4, seed=101 | 280,956,595 | 14,784 | 405 | 8,284 | best sweep candidate; 10.93% worse |
| Tensor, J=4, lowbits=4 | 296,456,994 | 15,874 | 398 | 9,374 | 17.04% worse |
| Tensor, J=6, lowbits=4 | 292,579,032 | 15,134 | 412 | 8,634 | 15.51% worse |
| Four, J=2 | 581,355,368 | 32,264 | 384 | 25,764 | dominated |
| Four, J=3 | 438,497,288 | 23,900 | 391 | 17,400 | dominated |
| Four, J=4 | 374,745,247 | 20,066 | 398 | 13,566 | best Four; dominated |

The Tensor `lowbits=3` layouts for J=4 and J=6 were rejected because an
ANGLE circuit used 183 and 195 qubits, respectively, above the 128-qubit cap.

## Decision

Close this finite sweep:

- Tensor seed search moves only four Toffolis (`seed=0` to `seed=101`), far
  below the 1,456-ANGLE-Toffoli gap to the reference loader.
- For the tested Tensor construction, changing J from 5 loses more in
  Toffolis than it gains in total qubits.
- Four/banked J=2–4 is decisively dominated for this table.

Do not extend this grid with nearby J, lowbits, or random-seed values.  The
next loader work must introduce a different primitive or port a known stronger
banked/depth-aware loader as a whole family.

Raw artifact: `runs/loader-sweep-full-20261201-171125/candidates/results.json`
(ignored as generated output).
