# Loader profile — Tensor loss is family-wide, not a hotspot

This compares the public milestone reference loader with the valid signed-gauge
Tensor QROM rebuild.  Both represent the exact same 1,219 word rows at b7,
with 15 circuits, batch size 5, and 11 selection qubits.

| Family | Static Toffoli (sum) | Max circuit qubits | Instructions (sum) |
| --- | ---: | ---: | ---: |
| Milestone reference | 3,414 | 128 | 593,090 |
| Tensor QROM | 4,143 | 126 | 551,702 |
| Tensor minus reference | +729 | -2 | -41,388 |

Every one of the 15 Tensor circuits costs more: the per-circuit static
Toffoli deficit ranges from 37 to 57.  There is therefore no small set of
bad batches to hand-tune or replace.

The reference is deliberately heterogeneous: its circuits use either 120 or
128 qubits and reaction depths from 9 to 82.  Tensor uses 126 qubits and
reaction depth 11 in every circuit.  The reference's long-depth batches are
an intentional space/depth-for-Toffoli tradeoff, not an accidental outlier.

## Decision

Do not spend compute on a blind Tensor `J`/`K` sweep or individual-circuit
patches.  The next loader hypothesis is to reproduce or port the incumbent's
banked/depth-aware lookup primitive (or a stronger public loader) as a whole,
then screen it against the unchanged milestone word table.  This isolates
loader progress from the currently fragile factorisation and quantisation
work.

Raw measurement: `runs/loader-profile-20261201-165934/profile.json` (ignored
as a generated run artifact).
