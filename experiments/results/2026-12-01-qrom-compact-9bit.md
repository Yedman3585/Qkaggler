# QROM comparison — compact 9-bit survivor rejected on cost

Input factorisation: `9x126x45/refit.npz` from
`validate-safe-20261129-164345`, with `brot=9` and 1-shot local screens.
The factorisation passes chemistry acceptance (`error_2=19.4938 mHa`), so this
experiment isolates the circuit-loader cost.

| Builder | Score | Toffoli | Qubits | ANGLE Toffoli | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| reference | 804,790,360 | 22,600 | 756 | 16,912 | rejected on cost |
| tensor | 546,260,360 | 16,520 | 702 | 10,832 | best here; rejected on cost |
| four | 753,532,031 | 23,388 | 684 | 17,700 | rejected on cost |

For comparison, the locally reproduced milestone chemistry cost is
253,286,627.  Tensor QROM lowers cost by about 32% versus the generic
reference builder, proving that loader design is a material lever, but remains
about 2.16 times too expensive.  Four QROM became valid after padding the two
unreachable addresses required to make the 1,134-row compact table divisible
by four; it is nevertheless dominated by tensor.

## Decision

Do not run 64-shot verification or additional QROM variants on this 9-bit
factorisation.  The next chemistry line must preserve a valid lower-bit
`angle_words` table while modifying its loader/code structure, rather than
reconstructing words from float `U/W` and paying the 9-bit resource penalty.
