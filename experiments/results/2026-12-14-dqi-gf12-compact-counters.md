# DQI GF(2^12) compact-counter structural candidate

The compact-counter builder uses the minimal bit width for the five EEA
degree counters. It was combined with the best schedule from the previous
sweep (`shorten=3`, 219 iterations) and checked with the official verifier at
102,400 shots for every salt.

| salt | status | score | repetition factor | value errors | phase errors |
|:---|:---:|---:|---:|---:|---:|
| default | PASS | 23,993,471,462,885 | 1.1912604648 | 0 | 0 |
| s1 | PASS | 23,993,464,170,735 | 1.1912604648 | 0 | 0 |
| s2 | PASS | 23,993,464,228,956 | 1.1912604648 | 0 | 0 |

The emitted circuit has `Q=1888`, mean Toffoli count about 5,650,440, and
the same SHA-256 across all salt checks:
`adf3abca2095719d32e397308f2875123f185992fd3e308876216bb2023d83f6`.

Compared with the non-compact `shorten=3` candidate, the official DQI cost is
lower by about 0.816%. This is a real structural gain, not a toy-only result.
The candidate is still far from the public `Q≈900, T≈316k` frontier; the next
structural work should target polynomial workspace and product reuse.
