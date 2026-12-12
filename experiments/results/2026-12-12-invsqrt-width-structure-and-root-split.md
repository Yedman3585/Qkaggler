# 12 December: invsqrt minus one qubit — width structure of `19ac00a3` and a coarser root (m = 6)

Question (user, 11 December: "переключаться на главный рычаг к 34"): the main lever to 34 is one invsqrt qubit
(about +0.32 overall).  34 from invsqrt alone needs 35 qubits at C <= 1,662.7 (-7.5 against today's 1,670.2), or
34 qubits at C <= 1,711.6 (+41); 35 qubits breaks even at +47.7.  The 8 and 10 December gates closed edits of the
36-qubit circuit and k2 parking.  This note maps exactly what fills the 36 wires and prices the one new idea found,
a coarser root split.

**Verdict: no path to 34 that we can build in time.**  The only new lever (root split m = 6) nets somewhere in
-45..+140 Toffolis at 35 qubits (overall 34.26..33.05; 34 only at the optimistic end) and needs a generator of the
quality of `19ac00a3`, which we do not have.  Gate A1 (section 4) then priced its correction table at 63-90 ANDs
forward at equal precision (stop bar: 60), so the branch is closed.

Data: WSL `~/ds/inv` (`prof36.npz` live/Toffoli profile, `snaps1.npz` snapshots every 500 ops, `Wv9110.npy` word,
`ops_numbered.txt`, `roles36.txt`).  Scripts and logs: `tools/invsqrt_width/` (`livemap.py`, `idle.py`,
`rowview.py`, `dep.py` with `dep7500.log` and `dep_all.log`, `wq.py`, `anf.py`, `qcount.py`, `factcheck.py`,
`cubgate.py`, `g8drive.py`, `a1gate.py`, `a1b.py`).

## 1. What fills 36 wires

Long-lived wires (live intervals of 1,000 ops or more) and short temps at the width-36 ops (`livemap.py`):

| region (ops) | long-lived | temps at peak | what the long-lived wires are |
| --- | ---: | ---: | --- |
| MAIN forward (6,000-9,110) | 34 | 2 | a 24-wire dividend/quotient register (ends as W0-W20 + 3 garbage wires) + root bits Q0-Q6 (the divisor) + 3 k flags |
| END (9,110-11,700) | 34 | 2 | word W0-W23 (W24 is always 1) + 3 garbage + Q0-Q2 + 3 k flags + an explicit k3 flag (q20) |
| MAIN reverse (12,000-23,000) | 32-33 | 3-4 | the forward state run backwards |
| late reverse (24,000-33,000) | 26-31 | 5-10 | cheap to narrow, but must be narrowed |
| NORM and ROOT (0-2,000) | 10-27 | up to 9 | multi-AND temps |

* Each MAIN row adds the divisor into the remainder window at one Toffoli a bit.  The next carry is made while the
  previous one is still live, e.g. ops 7,004-7,012: `CCX q21 q23 q22` makes the new carry, five CX later
  `HMR q27` drops the old one.  So two carries are alive at every handover.  One carry would need in-place
  (Cuccaro-like) cells: about +1 Toffoli a bit a row, +150 or more over MAIN forward alone.
* The word's top bits W21-W23 are not stored during MAIN.  They are made from Q3-Q6 at the END entry (ops
  9,039-9,109, 6 Toffolis); Q3-Q5 are released and q21 (Q6) is reused for W23.  Q0-Q2 stay.
* The k flags (q28, q32, q33) are untouched over ops about 870-9,110 and 11,690-34,700, i.e. through all of MAIN and
  the reverse.  Parking one needs a wire whose value the other wires predict, which is the same problem as erasing
  and recomputing a data wire.

## 2. Redundancy between the root and the word

`wq.py`, `dep.py`, `anf.py`:

* H(W23 | Q) = 0.009 bits, H(W22 | Q) = 0.024, H(W21 | Q) = 0.049, H(W20 | Q) = 0.092, H(W19 | Q) = 0.178 bits, yet
  each costs a whole wire.  The root bits and the top word bits overlap by about 3 wires.
* Exact functional relations at the end of MAIN (ops 8,500 and 9,000; wire roles from `roles36.txt`):
  W20 = f(Q1-Q6, W19) and W19 = f(Q0-Q6, W18) (7- and 8-wire supports); Q1 = f(Q0, Q2-Q6, W16-W19) and
  Q2 = f(Q1, Q3-Q6, W17-W20) (10 and 9 wires, so only one of them could go); Q0 is a function of 14 wires except on
  64 input groups.
* But these functions are bits of a reciprocal of Q: f for W20 has 58 ANF monomials of degree 7.  So erasing a wire
  and recomputing it where it is needed again (END, MAIN reverse) costs about 20-50 Toffolis each time.  This is the
  "not quadratic" finding of 8 December, now explained.
* The garbage wires q24, q25, q29 are functions of the other 33 wires except on 8-19 input groups during MAIN
  (op 7,500), and exact functions with no small support in END (greedy 14-wire supports leave H = 0.58).

## 3. The coarser root split m = 6

ThemBones' generator `invsqrt_fc_g8.py` is written for any root split m (its `a_top` covers m = 7 and 8).  Their
configs (`cfg_b312g`, `cfg_dq18c`, `cfg_M`) all use m = 7, as does `19ac00a3` (Q0-Q6 stored, Q7 = 1 implicit).
With m = 6 the root has one stored bit fewer:

* Gain: Q0 (q15) controls 121.4 of the 1,433.25 executed Toffolis of `19ac00a3` (31.0 before MAIN, 20.0 MAIN
  forward, 5.5 END, 31.4 MAIN reverse, 33.5 late reverse), and its wire is live through MAIN, END and MAIN reverse.
  With one root step fewer, m = 6 saves about 120-130 Toffolis and the 36th wire there.
* Cost 1, the cubic term.  The self-consistent DIV1 (y + alpha y^2 = K eps, alpha = 0.75 / K) matches the series to
  second order and leaves about eps^3 / 4.  `cubgate.py`, exact over all inputs, errors in LSB of the 25-bit word:

  | m | max eps | residual without table | table on the top bits of y | leftover | table output |
  | ---: | ---: | ---: | --- | ---: | ---: |
  | 7 | 2^-7.0 | -4.0..+3.9 | 5 bits | 0.35 | ~5 bits |
  | 6 | 2^-6.0 | -32.2..+29.9 | 8 bits | 0.37 | ~8 bits |

  At m = 7 ThemBones fold this into a 6-AND, 5-input program (`src_dq18c/cub_rot2e6e_acc.json`).  At m = 6 it is an
  8-input, 8-output function: an optimised AND/XOR program of perhaps 30-100 ANDs, or about 100 Toffolis as an
  arithmetic cube, paid again in the reverse.  That is +60..+200 Toffolis.
* Cost 2, range.  delta grows by one bit (+-2^14 -> +-2^15) and theta = 32 delta / d by two (+-2^10 -> +-2^12,
  `factcheck.py`), so DIV1 needs two more digits: about +15..+40 forward and reverse.
* Cost 3: the NORM/ROOT and late-reverse temps still reach 36 and have to be cut to 35: about +10..+30.
* Net at 35 qubits: about -45..+140 Toffolis, i.e. overall 34.26..33.05.  Break-even is +47.7; 34 needs <= -7.5, so
  it needs the cheap end of every cost.  The error budget at m = 6 (other truncations) is not checked.

| C change at 35 qubits | -45 | -25 | -7.5 | 0 | +25 | +47.7 | +100 | +140 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | 34.260 | 34.121 | 34.000 | 33.949 | 33.782 | 33.632 | 33.298 | 33.051 |

* Feasibility: this needs a full generator at the level of `19ac00a3`, and we have none.
  * ThemBones' full pipeline is local (`syed_portfolio/thembones/invsqrt/src_dq18c`, 68 files: g8 + the `norm`,
    `w26`, `h1c` patches, narrowers, emitters).  It reached 39 qubits at 1,379.4 Toffolis
    (`record/stack_dq18c.log`), so m = 6 there gives at best about 38 qubits.
  * The public g8 alone with its shipped defaults (m = 8, no patches) builds a valid circuit at 2,152 Toffolis and
    54 wires (`g8drive.py`, 3,202 samples, no phase failures).  With m = 7 and the other knobs at their m = 8
    defaults it is invalid.
  * The 39 -> 37 -> 36 steps (maoxin123's 37-qubit circuit, then `19ac00a3` from the dataset
    ozertuu/quantum-sim-linalg-cache) are not available as code.  Redoing them for m = 6 is the whole of other
    teams' work.

## 4. Gate A1 (12 December, later): the m = 6 correction table is about ten times the m = 7 one

Run at the user's request (protocol "structural search").  Hard stop: more than 60 ANDs forward, or worse
precision, closes the branch with no generator work.  Scripts `a1gate.py` (table model, Shannon bound) and `a1b.py`
(greedy split variable, local search over the table values); all 3,133,452 inputs; errors in LSB of the 25-bit word.

* Model: the self-consistent DIV1 leaves resU (cubic and higher).  A table on the top t signed bits of y (t - 1
  folded bits plus the sign, one's complement mirror) adds an integer number of U units.  Leftover = max |resU - o|.
* Smallest leftover per table size:

  | signed input bits t | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | m = 7 | 0.775 | 0.431 | 0.277 | 0.195 | 0.159 | 0.142 | 0.134 |
  | m = 6 | 5.409 | 2.928 | 1.509 | 0.803 | 0.470 | 0.303 | 0.204 |

  m = 6 needs 9 folded bits (t = 10: 1,024 cells, 9 output bits) to match what 5 folded bits give at m = 7.  With
  8 folded bits it is at least 9% worse (0.303 against 0.277).  Section 3 assumed 8 bits.
* AND count, forward only, the same method on both sides:

  | table | leftover <= | ANDs (`a1b.py`) |
  | --- | ---: | ---: |
  | ThemBones' m = 7 cubtab, 5 folded bits | (theirs) | 10; their program `cub_rot2e6e_acc.json` has 6 (checked by simulation) |
  | m = 7, 5 folded bits | 0.346 | 7 |
  | m = 7, 5 folded bits | 0.277 | 11 |
  | m = 6, 8 folded bits | 0.346 | 73 |
  | m = 6, 8 folded bits | 0.320 | 75 |
  | m = 6, 9 folded bits | 0.346 | 91 |
  | m = 6, 9 folded bits | 0.277 | 105 |

  Our method is 1.2-1.7x above ThemBones' optimised programs at m = 7.  Scaled by that, m = 6 needs 63-90 ANDs at
  equal precision and 44-62 at 25% worse precision.  The success bar was 40.
* Net at 35 qubits with these numbers: table forward, plus 0.5-1x again in the reverse, minus today's 6; DIV1
  +15..+40; narrowing +10..+30; gain -120..-130.  About -20..+118 Toffolis at equal precision, centred near the
  +47.7 break-even (overall about 33.6).

**Gate result: closed.**  Both stop conditions fire: more than 60 ANDs at equal precision, and worse precision at
the table size that comes near 60.  A2 (the integer m = 6 chain) was not run; no generator work starts.

## Not done

* `dep.py` over all regions was stopped by the system for low memory after ops 6,000-11,000 (`dep_all.log` keeps
  that part).  The MAIN snapshots it covered agree with op 7,500.

Closed together with the 8 and 10 December notes: invsqrt has no lever that we can build and price below its gain
before 20 January.  Reopen only with a 36-qubit-quality generator in hand.
