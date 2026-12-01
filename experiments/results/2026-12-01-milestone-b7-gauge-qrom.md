# Milestone b7 signed-gauge QROM comparison — baseline loader remains better

Input: public milestone `9x127x46` submission with 1,219 existing 7-bit angle
word rows.  The table was transformed into signed Givens gauge before circuit
generation so tensor/four loaders could consume it.

The transformation is exact for the verifier's metric: the minimum absolute
overlap of every decoded vector before and after was `0.9999999999999997`.
`error_1`, `error_2`, `Lambda`, `E_gap`, and `lambda_eff` changed only by
floating-point noise (at most `5.2e-16`).  It therefore preserves the physical
factorisation rather than re-quantising it.

| Builder | Score | Toffoli | Qubits | ANGLE Toffoli | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| milestone reference | 253,286,627 | 13,328 | 405 | — | incumbent |
| tensor, J=5 | 280,994,603 | 14,786 | 405 | 8,286 | valid; 10.94% worse |
| four, J=3 | 438,497,288 | 23,900 | 391 | 17,400 | valid; dominated |

All three use the same word metrics: `error_1=19.995851 mHa`,
`error_2=19.999800 mHa`, and `lambda_eff=46.923700`.  Neither generated
variant passed the cost-promotion gate, so no 64-shot verification was run.

## Decision

The signed-gauge conversion is a validated reusable primitive.  Generic
tensor/four QROM replacement is not an improvement for the b7 milestone word
table.  Future loader work must profile and reproduce the incumbent's 13,328
Toffoli design or a known stronger public loader (for example the public v37
family), not sweep these defaults again.
