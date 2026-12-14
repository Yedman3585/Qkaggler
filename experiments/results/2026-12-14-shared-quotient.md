# Shared-control quotient probe

Replace `init_gf2_div_with_scaffold` + controlled XOR + division cleanup with
inverse-with-scaffold + shared-control GF(2^12) multiply into the target +
inverse cleanup. Both call sites in forward and reverse EEA use the option.

In an isolated block, the alternative matched the existing kickmix path on
1042 inputs including zero denominators, with two simulator measurement seeds;
sampled phase and scratch also passed. Baseline: Q=109, static T=390. New:
Q=112, static T=369. This comparison alone does not prove full correctness.

Toy DQI official screens (256 shots, seed 7, log2_delta 0, b=12, compact
counters and halting, shared-control multiplier as common baseline):

| m,n | baseline Q,T | candidate Q,T | static Q²T reduction | result |
|---|---|---|---:|---|
| 31,6 | 332,119633 | 335,117113 | 0.329% | PASS |
| 63,8 | 381,167185 | 384,164161 | 0.256% | PASS |

Q²T above uses static T, not official mean Toffoli or repetition factor.

## Full GF(2^12) verification reported by user

The same circuit, SHA-256
`cbf3e3f4604aa9fc570b370be24c26bcb6a3c9b545d1abc197a77200fe98d808`,
passed 102400 shots with zero value and phase errors on each salt:

| Salt | Cost | Mean Toffoli | Q |
| --- | ---: | ---: | ---: |
| default | 21103574120595.133 | 4959360.479882812 | 1890 |
| s1 | 21103571422177.133 | 4959359.845751953 | 1890 |
| s2 | 21103568271591.793 | 4959359.105361328 | 1890 |

The default cost is approximately 0.0525% below the shared-control baseline;
repetition factor is 1.1912604648115832 for both. This is the best measured
version of this reference-based decoder, not a verified improvement to the
separate public 33.6 portfolio. The s1 label follows the sequence requested;
the user confirmed that the third output was s2.

The prior shared-control baseline was reported by the user as PASS at 102400
shots on default, s1, s2, with Q=1887, default score 21114661371560.965,
and SHA-256 `371be6847b88d7a287e5de108ccdffd0ee5c79fe2954d2af64bbb41998253c9c`.
This is a reference-based research baseline, not the public 33.6 portfolio.
