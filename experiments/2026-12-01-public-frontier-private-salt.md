# Public 33.40 frontier and private-salt decision record

## Scope and evidence status

This is a research record distilled from the public Kaggle notebook
[`33.40 LB | Which Circuits Survive Private Salt?`](https://www.kaggle.com/code/alexchilton/33-40-lb-which-circuits-survive-private-salt)
(version 75 viewed on 2026-12-01), plus the public notebooks saved in this
repository.  The exact archive was imported as
`data/external/imports/public-33.40294-fffb91fe` on 2026-12-02.  Local
official verifiers accepted its DFTHC component at **249,036,082.33492** and
its invsqrt component at **60,159.24979**.  The DQI verification remains
unresolved: the exact default-salt run exhausted the local WSL memory, so its
public-board claim is not treated as a local result.

The notebook attributes the public artifacts to their original authors and is
released under Apache-2.0.  Preserve each downloaded archive's `NOTICE`,
license, receipt, source URL, and hashes; do not remove attribution when
reusing a public component.

## What the eight-character labels mean

`446917c9`, `3fb3bafb`, and `0a882b60` are short content identifiers used by
the public notebooks (SHA-256 prefixes), **not Git commit IDs**.  The official
tests are seeded from a submission hash plus a secret salt.  Consequently,
byte-changing a circuit, including swapping otherwise commuting gates, changes
the seeded test draw.  It is neither a verified optimization nor a safe
private-salt hedge by itself.

For DFTHC, an identifier denotes a coupled submission: `submission.npz` and
the complete family of 15 `angle_*.kmb` circuits.  Do not combine an NPZ with
loaders from a different artifact unless the official verifier accepts the
combined package.

## Strongest public portfolio observed

| Task | Public artifact | Claimed public / default-salt cost | Evidence and risk |
| --- | --- | ---: | --- |
| `invsqrt` | `446917c9` (a byte-near variant of `c04bf1d0`) | 60,159.2498 | 36 qubits; deferred phase repair, then two commuting CX swaps.  The notebook records a public-board score of 33.40294 for the assembled portfolio. |
| `dqi` | `3fb3bafb` | board estimate about 305,022,958,244; default-salt cost 306,423,123,329.59 | 900 qubits, about 316,111 Toffolis/shot.  It had one failed default-salt shot.  It is the cheapest observed public-board component, not a demonstrated robust private-salt winner. |
| `dfthcsos` | `0a882b60` | 249,036,082.33492 | 405 qubits, total Toffoli 13,108, `lambda_eff=46.910581858`; a weight refit on the same 15 loaders as `a066c07f`. |

Using the notebook's board-cost estimate for DQI, its stated geometric mean is
`33.402934674`.  This is an external public-board observation, not a score we
have reproduced.

The current local DFTHC milestone is 253,286,626.96 (T=13,328,
`lambda_eff=46.923700398`).  The public chemistry component is therefore a
different, materially better loader family, not a marginal alternative to the
generic Tensor/Four loader experiments logged elsewhere.

## Acquisition and local acceptance procedure

The public notebook's **Output** tab contains `submission.zip` (about
151.39 MB).  Its Input list identifies the upstream source `QCC | Shorter
Chemistry Loaders | LB 33.40294`, which also exposes `submission.zip` and a
`receipt.json`.

When an archive is obtained, store it without overwriting current work, for
example:

```text
data/external/public-33.40294/submission.zip
```

Then perform this sequence before any promotion:

1. Record source URL, Kaggle version/time, archive SHA-256, and its included
   license/notice files.
2. Extract into a new immutable directory, never into `submission/` or a
   current run directory.
3. Inventory the three top-level tasks and all 15 chemistry loader files.
4. Run our pinned official local verifier separately for `invsqrt`, `dqi`, and
   `dfthcsos`; save stdout, hashes, costs, qubits, and failure counts.
5. Make no byte changes before that baseline receipt exists.  Any transformed
   file is a new candidate and needs a new full verification.

Local receipts for the imported archive are under
`runs/external-portfolio-20261202-021042/dfthcsos-default-salt.json` and
`runs/external-portfolio-20261202-023530/invsqrt-default-salt.json` (run
artifacts are intentionally not committed).  The DFTHC family is a legitimate
immutable baseline for subsequent loader research; the complete portfolio is
not yet a locally verified submission because DQI has no such receipt.

## Private-salt interpretation

The private salt is unknown.  Passing the default salt, the public board, or
several named test salts is evidence only; it does not prove a private-board
pass.  One failing task produces an overall zero.

`3fb3bafb` is attractive for the public leaderboard but already has one known
default-salt failure.  The notebook reports more conservative public DQI
alternatives such as `3bfc0146`, `b183c793`, and `6f78ecdd`; each exchanges
some expected cost for different observed failure behaviour.  Select between
them only after local multi-salt runs on the exact bytes.  Do not claim that
any of these removes private-salt risk.

## 2026-12-05 invsqrt reachability evidence

The public 36-qubit invsqrt circuit was screened over all 3,133,452 legal
inputs and eight independent HMR-outcome assignments by
`optimizer/experiments/invsqrt_reachable_scan.py`.  It found one dead
conditional `CCX q28 q20 q19 if b2124`; `b2124` is never written, so the gate
never executes.  Removing it produced a 35,470-operation circuit which passed
the official full verifier at default, `phase-s1`, and `phase-s2`, but had no
meaningful mean-Toffoli saving.  It is a verified control, not a submission
improvement.

The scan also identified a separate semantic lead: `HMR q24 b1408` controls a
35-CCX cleanup branch.  Disabling the branch passes value/scratch checks in a
fast official screen until it fails by a half-turn phase at `x=10`.  The branch
may therefore be replaceable by deferred phase repair.  A direct quadratic
GF(2) repayment fit failed at five fixed circuit snapshots; any continuation
must use a time-indexed wire/pair feature search and full verifier promotion.

## Implication for the 35 target

Moving a 33.4029 geometric mean to 35 requires about a 4.78% GM increase.  If
only one task changes, its ratio must improve by roughly 15.0%, corresponding
to about a 13.0% cost reduction.  The public record shows recent gains have
mostly been refits or single-gate edits far below that scale.  Reaching 35
therefore needs a new construction in at least one track, not another generic
parameter sweep.

Recommended independent tracks after the imported public portfolio has a
local receipt:

1. **invsqrt:** run a time-indexed deferred-phase-repair search on `b1408` and
   then pursue an arithmetic/pipeline or width-level construction.  A single
   repair cannot supply a 13% one-track cut, but it can establish a reusable
   compiler method.
2. **DFTHC:** work from the 13,108-Toffoli loader family and search coupled
   word descent, dead-word placement, and batch-local loader recompilation.
   Do not return to the closed generic Tensor/Four grid.
3. **DQI:** redesign the selector/decoder or its reversible schedule; first
   obtain an exact multi-salt baseline under a sufficiently provisioned WSL.

Keep these lanes separate.  Every candidate needs its exact source hash,
generation command, official receipt, and a decision (promote, retain as
control, or stop) in the shared ledger.
