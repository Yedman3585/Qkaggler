# Sampled forward EEA register snapshots

`tools/dqi_eea_snapshot_probe.py` builds diagnostic prefix circuits exposing
both polynomial arrays and samples the official DQI input distribution. These
circuits are probes, not submissions. Each prefix starts with the same sampled
syndromes; it uses the compact degree/halting counter variant. The sample is
not exhaustive, and the output neither proves a zero invariant nor constructs
an invertible compression. Metadata and scratch registers are not in the rank.

On GF(2^4), n=6, m=15, 512 shots, steps 0,6,12,18,24,30 had affine ranks
(including the constant column) 25,67,65,69,69,61 of 73 columns. No whole
polynomial word stayed zero across all sampled shots at steps 6 or 24.

On GF(2^6), n=8, m=63, 1024 shots, steps 0,6,12,18,24,30,36 had ranks
49,123,130,121,129,133,121 of 133 columns. No whole word stayed zero across
all sampled shots at steps 6,12,24,30. At step 30 the rank rose from 125 on the
first half of shots to 133 on all shots, illustrating that apparent dependencies
can vanish with more samples. Full affine rank of the columns at that checkpoint
excludes a single fixed affine relation on these observed states; it does not
exclude nonlinear or dynamically controlled encodings.

The apparent compressibility implied by the input dimension is not a direct
bit-saving bound: reachable states can form a nonlinear subset, and reversible
compression needs an explicit encoding, workspace, reverse circuit, plus phase
and official verifier checks. The preliminary result discourages a fixed
position/linear-alias rule but leaves dynamic polynomial layouts open.

## Sampled sparse-layout sizing

The probe also counts occupied field words in both arrays on each shot. An
optimistic, state-specific accounting adds `degree*k` payload bits and
`ceil(log2(binomial(m,k)))` position bits separately for each array. This
assumes `k` is already known for free and allows a variable-size encoding;
it omits counts, fixed capacity, reversible addressing, metadata, scratch,
input-register constraints and computational cost. It is a sizing heuristic,
not a qubit count or a lower bound on a reachable-state compression.

For GF(2^4), n=6, m=15, 1024 shots, the raw arrays use 72 bits. At steps
6..30 the sample maximum occupied words was 14 out of 18; the optimistic
payload+positions maximum was 68 bits. For GF(2^6), n=8, m=63, 1024 shots,
the raw arrays use 132 bits; at steps 6..36 the sample maximum was 18 out of
22 words, with optimistic payload+positions maximum 120 bits. These maxima
are only observed sample maxima, not safe circuit capacity. Neither test
establishes a full-size saving or accounts for the rest of DQI.

## Cycle 1: contiguous active intervals, product reuse, recomputation

GF(2^6), n=8, m=63, 1024 samples, at steps 6,12,18,24,30,36: the maximum
observed sum of spans between first and last nonzero word in each array was
22 of 22 words at every checkpoint. A simplistic per-shot scheme retaining
those intervals plus four 4-bit endpoints would need up to 148 bits versus
132 raw array bits, before reversible addressing or cleanup. Endpoint metadata
may overlap existing degree registers; this toy calculation does not establish
whether a different representation or an implicit-boundary scheme can save Q.

The EEA source reuses quotient register `q_i` across the position sweep, but
conditionally swaps it with `reg_a[i]` during that sweep. Therefore a cached
parity or product of `q_i` cannot simply be reused across all positions; it
must be updated across swaps or confined to regions with proven unchanged
operands. No reusable product has yet been established or tested.

For the full reference control Q=1887, mean T=5,649,127.45, assuming constant
repetition factor, reducing Q by 8/24/48/96 can tolerate at most about
48,206/146,487/298,746/621,832 additional mean Toffolis respectively before
Q^2*T ceases to improve. These are design thresholds, not measured recompute
costs or verifier results. Input registers, overlap of lifetimes, phase,
uncomputation and any change in repetition factor must be included.

The interval experiment was repeated with seed 991 on GF(2^4), GF(2^5), and
GF(2^6), 1024 shots each and multiple steps. In all three, at least one sampled
post-initial checkpoint spans all available polynomial slots. This again
discourages one contiguous interval per array, without ruling out a different
encoding or proving anything for all inputs.
