# Post-frontier plan toward 35x

Status: **current as of 2026-12-05**.  This is the team-facing decision
record after importing the strongest public portfolio, completing the generic
DFTHC loader screens, and running the first exact reachable-domain invsqrt
scan.  It deliberately distinguishes a locally accepted artifact from a
public claim and from a research hypothesis.

Detailed historical results remain in the [DFTHC ledger](DFTHC_EXPERIMENT_LEDGER.md)
and the [public portfolio record](2026-12-01-public-frontier-private-salt.md).

## Baseline and scale of the target

| Track | Present best artifact | Local evidence | Cost / resource fact |
| --- | --- | --- | ---: |
| `invsqrt` | public `c04`-family, hash `446917c9…` | **Passed** official full verifier | 36 qubits, 60,159.2498 |
| `dfthcsos` | public `0a882b60` family | **Passed** official full verifier | 249,036,082.3349, 13,108 Toffolis, `lambda_eff=46.910581858` |
| `dqi` | public `3fb3bafb` | **Not locally accepted**: exact verifier OOM in WSL | public-board estimate about 305.0B; 900 qubits |

The public-board portfolio observation is `33.402934674`, not a locally
reproduced final score because DQI has no exact receipt.  Moving that geometric
mean to 35 requires a ratio improvement of **1.15040**.  If only one track
changes, it needs a **13.074% cost reduction**:

| Single-track thought experiment | Required approximate cost |
| --- | ---: |
| `invsqrt` alone | 52,294 |
| `dfthcsos` alone | 216.48M |
| `dqi` alone | 265.14B |

This is the central planning constraint: a parameter tweak may be useful
evidence, but cannot by itself justify a 35x claim.

## Closed or deliberately deprioritized work

Do not allocate an overnight machine to these without new evidence:

1. Generic DFTHC continuous shrink followed by b7/b8 rounding/refine/refit;
   the useful continuous margin vanished during finite-bit encoding.
2. The completed Tensor/Four grids, adjacent QROM seeds, and the old RM
   schedules.  They are documented in the DFTHC ledger and do not approach the
   public 3,304-static-CCX loader family.
3. Blind public-word row permutations or the completed shared-topology safe
   portfolio.  Its best static total was 4,141 CCX, versus the public 3,304.
   The prepared `explore`/`max` variants only vary an already losing primitive.
4. Direct local deletion/replacement of reachable `invsqrt` CCX/CCZ/CSWAP.
   The full-domain, eight-HMR-branch scan found exactly one syntactic dead
   operation, `CCX q28 q20 q19 if b2124`.  It never executed, so deleting it
   changed 35,471 operations to 35,470 but not mean Toffoli cost.  The derived
   circuit passed three full salts and is **not** a score candidate.
5. More `ultra_v3` parameter sweeps.  Its recorded best cost (~106,925) is far
   behind the 36-qubit public baseline (~60,159); a LUT-only improvement cannot
   bridge that architectural gap.
6. DQI verification with altered batch size as a workaround for memory.  That
   changes the shot scheduling and is not an exact comparison.

## Active research tracks

### P0 — invsqrt: time-indexed deferred-phase repair

The highest-information active hypothesis is the 36-qubit public circuit's
measurement branch `b1408`.

- It follows `HMR q24 b1408` and controls **35 CCX** plus a larger reversible
  cleanup sequence.
- Disabling that branch on a 16,384-input official fast screen preserved value
  restoration and scratch cleanup up to the point of rejection, but failed at
  `x=10` with an exact `-0.5`-turn phase error.  It is therefore a credible
  *phase-only* branch, not a valid deletion.
- The phase discrepancy did **not** fit a degree-two GF(2) polynomial of the
  22 input bits, nor of all 36 quantum wires at five fixed snapshots around
  the branch (2,064 sampled `b1408=1` rows).  A one-location `Z/CZ` repayment
  is ruled out by this evidence.

The implemented **time-indexed GF(2) phase miner** is
`tools/start_nightly_invsqrt_phase_miner.ps1`.  It collects later wire and
wire-pair features at multiple legal insertion points, seeks a small
representation of the half-turn discrepancy, and writes a candidate with
conditional `Z/CZ` repayments only when it also matches held-out input values.
Its promotion ladder is:

1. independent held-out phase samples;
2. official fast verifier;
3. full default, `phase-s1`, and `phase-s2` verifiers;
4. only then compare mean Toffoli cost.

The short smoke run (64 input values, four cuts) found a 21-term training fit
which failed all 32 held-out rows.  The full scan completed on 2026-12-05 with
4,096 disjoint inputs, eight HMR draws each, and 32 legal cuts: its 3,098-rank
training fit used 1,556 terms and **failed the held-out inputs**.  It emitted
no circuit, as intended.  This rules out a replay of the same `b1408`
time-indexed linear/quadratic (`Z/CZ`) feature library; increasing `MaxTerms`,
changing the seed, or repeating the scan is not useful.

The next bounded invsqrt screen is
`tools/start_nightly_invsqrt_branch_census.ps1`.  It excludes `b1408` and
tests each other independent HMR branch in two forms: whole-branch removal and
removal of only its conditional Toffoli-like gates while retaining existing
phase corrections.  It accepts a KMB only when sampled `x`, scratch, and phase
all agree.  An eight-branch smoke established that the first family
(`b1613`, `b1604`, `b1606`, ...) restores value and scratch but has a half-turn
phase discrepancy; no candidate was emitted.  The census is therefore a
funnel for ranking real phase-only leads, not a claim of a score improvement.

The first full census (`4,096` inputs × `16` draws) covered 30 eligible
branches and emitted six *sample* candidates.  The first fast official screen,
`toffoli_only-b474`, failed with a half-turn error at `x=68`.  This is expected
for a stochastic circuit: changing the KMB changes its hash-derived HMR random
stream, so equality under common exploratory seeds is only a prefilter.  Use
`tools/screen_invsqrt_branch_candidates.ps1` to resume all remaining official
candidate screens; a rejection is recorded and does not stop the next one.
That screen has now completed: **all six of six** sample candidates failed the
official fast screen, at `x=1..68`, each with an exact half-turn error.  Thus
single-branch deletion without a new, seed-robust phase synthesis is closed for
the 30 screened independent branches.  Do not rerun this census or reverify
these six KMBs; retain their measured phase-only behaviour only as input for a
future joint phase-polynomial or reversible-cone construction.

The next finer screen is `tools/start_nightly_invsqrt_toffoli_ablation.ps1`.
It deletes each conditional Toffoli-like gate one at a time in the largest
independent branches and, for CCX, also tries cheap conditional `CZ`/`Z`
replacements.  A one-gate smoke on `b1613` preserved value and scratch but no
variant preserved phase, so this is a bounded search rather than a presumed
improvement.  It is useful because whole-branch deletion can hide a locally
redundant gate behind a necessary phase gate.

Even perfect removal of a branch that fires half the time saves only roughly
17.5 mean Toffolis, about 1% of invsqrt cost.  Its value is proving a reusable
method and opening several such branches; it is not alone a 35x solution.

### P1 — DFTHC: co-design finite-bit words and a loader

The public factorisation is at the 20 mHa boundary, so word-preserving loader
work and physics-changing factorisation work must remain distinct.

The live construction-level target is a new objective that jointly prices:

- b7 finite-bit error and refitted physics;
- word-table structure, dead/live word placement, and batch grouping;
- the concrete banked/depth-aware loader's static and measured cost.

This is **not** another shrink or Tensor/Four sweep.  It needs a new builder
or a port of a stronger banked loader source, then a compiler-aware finite-bit
optimizer.  With other DFTHC terms fixed, an isolated 13% total-Toffoli cut
would require an implausibly large reduction in the current loader component;
the credible route combines a different loader with deliberate chemistry
margin and refit.

### P2 — DQI: decoder/selector architecture, after exact baseline capacity

Before comparing DQI circuits, provision WSL enough for the official run.  The
observed local OOM occurred with about 4.7 GB anonymous RSS under a constrained
WSL memory limit.  A safe exact-screen setup needs an explicit, user-approved
WSL memory configuration and a normal verifier batch size; it must not use the
invalid low-batch substitute.

Once exact receipts are possible, run a multi-salt portfolio comparison for
the public alternatives (`3fb3…`, `3bfc…`, `b183…`, `6f78…`) if their exact
bytes are acquired.  This improves private-salt risk selection, not raw score.
The raw-score research direction is a new GF(2^12) selector/decoder schedule
with reusable products and lower live-qubit width; it requires generator
source, not binary KMB patching.

### P3 — invsqrt: a new width-and-pipeline construction

The public 36-qubit family remains the target.  Merely reaching 35 qubits at
the same Toffoli-equivalent cost saves only 2.78%; a 35-qubit circuit still
needs roughly 10.6% lower per-shot Toffoli-equivalent cost to clear 35 alone.
The meaningful route is a reconstructed arithmetic pipeline with a different
normalisation, carry/borrow lifetime, or approximation layout — not another
commuting-gate edit.

## Hardware and reporting policy

The second laptop should not receive the full competition archive merely to
repeat closed sweeps.  It can run compact invsqrt work once the 301 KB public
`invsqrt.kmb`, repository `kickmix.so`, and verifier are present.

For every active candidate, retain only:

1. source hash and generation command;
2. machine-readable report and relevant log tail;
3. official verifier receipt(s), including salt(s);
4. a one-line decision: promote, keep as control, or close.

Generated artifacts under `runs/` remain out of Git.  Commit source, scripts,
and this evidence record only.
