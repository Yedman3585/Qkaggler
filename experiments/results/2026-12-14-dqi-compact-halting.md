# Compact halting counter on GF(2^12)

User-reported Kaggle verification of `shorten=3`, compact degree counters and
compact halting counter, on the same circuit (SHA-256 beginning `bffd4051`).
The three full runs each used 102,400 shots and returned PASS with zero value
and phase errors and repetition factor 1.1912604648115832. The outputs were
reported in default, s1, s2 sequence; the verifier JSON itself does not record
the salt.

| run | score | mean Toffoli | qubits |
| --- | ---: | ---: | ---: |
| default | 23,962,487,651,461.65 | 5,649,127.44993164 | 1887 |
| s1 | 23,962,483,725,722.37 | 5,649,126.524443359 | 1887 |
| s2 | 23,962,490,195,922.293 | 5,649,128.049785156 | 1887 |

Compared with compact degree counters alone (default 23,993,471,462,885.395),
the cost fell by approximately 0.129%. Compared with the original `shorten=3`
reference, the reduction is approximately 0.944%. These are empirical
verifier results, not a proof over every possible input, nor an improvement
to the separate public 33.6 portfolio.

The current reference stores `n+3=73` field words in each of two arrays.
At degree 12 this is 1,752 physical qubits, including the 840 syndrome
qubits reused in `reg_a`. The arrays overlap in lifetime and are swapped,
so one cannot simply alias them; reducing this requires a revised reversible
algorithm and accounting for uncomputation. The peak total is Q=1887.

The independent `tools/dqi_decode/gf4096_tower42.py` constructs 42 bilinear
terms for multiplication in the polynomial basis and checks all 144 input
basis pairs. This establishes the classical bilinear identity, not a reversible
gate-count or workspace improvement. A future circuit implementation must
account for linear transforms, controlled products, uncomputation and phase,
then pass toy and full official verifier gates.
