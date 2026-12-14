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

Q²T uses static T, not official mean Toffoli or repetition factor. Full
GF(2^12) construction and default/s1/s2 verifier checks are outstanding.

The prior shared-control baseline was reported by the user as PASS at 102400
shots on default, s1, s2, with Q=1887, default score 21114661371560.965,
and SHA-256 `371be6847b88d7a287e5de108ccdffd0ee5c79fe2954d2af64bbb41998253c9c`.
This is a reference-based research baseline, not the public 33.6 portfolio.
