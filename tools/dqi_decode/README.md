# DQI decoder decoding tools (December 2026)

These tools are for reverse-engineering the frontier DQI circuit `4b572141` (Tony Li's 32.85306 package), which exists
only as recovered KMX.  They work on WSL with the project venv (`.venv-linux`, Python 3.13 + NumPy).  The data lives
in `~/dqiw/` (`4b57.ops`, `tables.bin`, `4b57.kmx.ranges.json`).

## Snapshots

`dqitrace.cpp` is a bit-parallel classical simulator.  It writes full-state snapshots at chosen op indices plus the
ground truth of every shot (error positions and values, syndromes, MBUC words).  With `W = 16` it runs 1,024 shots.
Change `constexpr int W = 16;` to `128` for 8,192 shots.  Span tests need more shots than the dimension tested, so
use 8,192 shots for anything above about 300 dimensions.

```sh
g++ -O3 -march=native -std=c++17 -pthread -o dqitrace128 dqitrace.cpp   # after setting W = 128
./dqitrace128 run 4b57.ops tables.bin SEED 0 snaps.txt PREFIX            # snaps.txt: one op index per line
```

The run takes about 15 s for the whole 69.8M-op circuit.

## Analysis modules

* `model.py`
  * GF(2^12) arithmetic (official modulus `0x1053`) and GF(2^24) = K[theta], theta^2 + theta = 2048.
  * Snapshot and truth readers, and a GF(2) span class.
  * The classical model of the D70 `night_c27` quadratic-node Thiele extractor.
* `linfun.py` recovers, for every qubit that is affine in the syndrome bits, its functional as a polynomial
  A_q(x) = sum_r A_r x^r over K, where the value is sum_j Tr(e_j A_q(X_j)).  It also evaluates these polynomials at
  the nodes t + theta.
* `polyk.py`: dense polynomial arithmetic over K.
* `nodesplit.py`: Cantor–Zassenhaus splitting of a product of irreducible quadratics.
* `allnodes.py` takes the gcd of the functionals of the linear qubits at each snapshot.  It factors the gcd into
  quadratic nodes and prints the order in which nodes are consumed.
* `mult2.py` checks node multiplicities.
* `probe4.py` finds qubits that are linear in the monic error locator (scale-invariant locator detection).
* `nodeblk.py`, `kinds.py`, `opwin.py`, `opsmm.py` are op-stream tools: Toffoli blocks, gate kinds per stage, and op
  windows.
* `d70census.py` runs Syed's D70 builder (from `syed_portfolio/.../vendor/d70-source`, staged in `~/d70/source`) in
  `--census` mode.  It gives per-stage static T without emitting the circuit.  The output is saved as
  `d70_census_stages.log`.

## Continued-fraction model of the frontier extractor (11 December)

* `cfmodel.py` is the exact classical model.
  * R(x) = sum_j c_j/(x + X_j) = Omega/Lambda, with c_j = e_j X_j U(X_j) and U = prod q_i^2.
  * The continued fraction (CF) is of R_0 = Lambda/Omega.  Slot k has P_k = R_k mod q_{s_k} (a linear polynomial
    a + b x), and the update is (num, den) <- (den, (num - P_k den)/q_{s_k}).
  * `cf()` returns the quotients and a per-slot validity mask.  Slot k is well defined iff the weight is >= k + 1.
* `cfprobe2.py PREFIX OP inv` tests candidate slot orders.  For each slot it checks whether all 24 bits of P_k are
  GF(2)-linear in the qubits at a snapshot.
* `cfgreedy.py PREFIX OP 0,0,1,1` extends a known prefix one slot at a time.  This is how the frontier's slot order was
  recovered.
* `cftime.py PREFIX` lists which P_k are stored at each snapshot.  `4b57_cf_quotient_timeline.txt` holds this for 176
  snapshots between ops 20.0M and 29.9M.
* `rprobe.py PREFIX OPS MS` probes the CF remainder R_m at the unconsumed nodes in several encodings (value,
  derivative, reciprocal, and projective scaled by 1/Lambda or 1/Omega).  None matched inside the big blocks.
* `tat.py DIR OPS BASE LIST` gives the static Toffoli count from BASE to each op.
* `blkhist.py` and `blkshow.py` give Toffoli block histograms and the operand structure of the blocks.

See `experiments/results/2026-12-11-dqi-decoder-decoding-progress.md` for what these tools found.

## Operand and representation probes (11 December, late)

* `lintrack.cpp` (`lintrack OPSFILE LO HI OUT.bin`) records every Toffoli in an op window with its two control forms
  as GF(2) masks over the window-start qubits, the constant, and earlier products.  `ltblocks.py`, `ltcomp.py`,
  `ltsummary.py`, `ltseq.py`, `ltdump.py` and `ltblk1134.py` segment those records into product blocks and
  components and print their (T, dim X, dim Y) census, sequence, supports and targets.
* `ltgrow.py FILE.bin OP0`: where the X and Y spans of one component gain dimensions (the 42-term K-product shows as
  six "2 new, 1 old" steps followed by 25 old ones).
* `kmeval.py LTBIN SNAPPREFIX SNAPOP OP0 OUT.npz` evaluates every control form of one component on real shots
  (the lintrack window must start at the snapshot op); `kmtest.py` and `kmchunks.py` match the X/Y spans and each
  42-Toffoli chunk against model quantities.
* `rcheck.py`, `rcheck2.py`: which local functions of R = Omega/Lambda at the nodes are affine at a snapshot.
* `rcheck3.py PREFIX OPS M`: projective encodings of the CF remainder normalised by Lambda or Omega, and the
  Wronskian W_M/Lambda^2.  `rcheck4.py PREFIX OPS M MREF`: the pair scaled by 1/sqrt(W_MREF).  These found the
  extractor's node representation (results md section 3.6).
* `xprobe.py`, `xprobe2.py`: apply functionals found at one op to a later snapshot (useful only while the
  registers do not move).
* `gf4096_tower42.py OUT.txt` builds and checks a 42-term GF(2^12) product (GF(8) tower); `flip12.cpp` is a
  flip-graph search over GF(2^12) product schemes (no flips found from 42).

## Converter and return-chain probes (11 December, night)

* `convprobe2.py`, `convprobe3.py PREFIX OPS [GROUPS]`: converter candidates.
  * The candidates are A, B, C, D (the square-root parts of the padded Lambda and Omega), the Euclid remainders and
    cofactors, the Bezout preimages P, Q, P', Q' and Y, Z for the multiplier N, and node values.
  * Each candidate is tested as GF(2)-affine at snapshots.
* `convcf.py PREFIX OPS|all [NODES] [GROUPS] [EVERY]`: model of the converter's q-adic Euclid.
  * Digits P_k = (u_k/w_k)(nu); w_{k+1} = (u_k - P_k w_k)/q.
  * RHS rows c, d are reduced every EVERY steps.
  * Use `3169` repeated 16 times with EVERY=2; this matches the frontier.
* `rowprobe.py PREFIX OPS NAMES [EVERY]`: which coefficients of the model's RHS rows are affine.
* `rhsnode.py PREFIX OP STEP ROW [PRIOR]`: scans all irreducible x^2 + x + g for the node of one RHS reduction.
* `convmult.py`, `convmult2.py PREFIX OPS`: Bezout preimages for multipliers q^k, x q^k and N (A basis or r1 basis).
* `findF.py PREFIX OP KIND [DF] [NSHOTS]`: solves for an unknown classical multiplier F (deg <= DF) that makes a
  Bezout component affine.  The condition is GF(2)-linear in F.  It recovers N exactly at 37.47M.
* `affinetest.py`: fast affinity test of many candidate columns (64 random left-null-space combinations).
* `spantest.py`, `linrep.py`, `linrep2.py`, `nodefind.py`, `nodefind2.py`: express component operand spans in model
  quantities and locate quadratic nodes or K-points.
* `tcount.py OPSFILE C0,C1,...`: static CCX + CCZ + CSWAP per window.  `opcount.py OPSFILE LO,HI ...`: op-code
  counts, conditional ones marked.
* `meantof.py PREFIX`: mean Toffolis per segment from a `dqitrace` run whose snapshots sit at the segment
  boundaries.  The tracer stores the running Toffoli sum at each snapshot.
* `dqitrace_fix.cpp`: tracer variant whose stress mode 2 uses weight 35 with fixed error positions.
* `bituse.py OPSFILE LO HI [END]`: for the classical bits written in an op window (HMR outcomes, BIT_STORE, BIT_INVERT),
  where they are first read later.  It finds HMR phase fixups deferred from the forward chain to the return.

## Data for a new machine (13 December)

`data/` holds the two small inputs; copy them into `~/dqiw/`:

| File | Size | SHA-256 |
| --- | ---: | --- |
| `data/tables.bin` | 33,068 | `da7c68c0605744851c414d3f377fc6115844bd1c0fbdf7845dafd412a7700456` |
| `data/4b57.kmx.ranges.json` | 2,106 | `30f0cbb2c054d697eee81ae20a6732e811030d3b6bf111d88c2edb1c064c56d2` |

`tables.bin` can also be rebuilt with `tools/dqi_shots.py tables tables.bin`.

`4b57.ops` (1,395,860,364 bytes, SHA-256 `15924dfcd9acbb50d88fb5e5c8988a43fcb093a323b3a85dc02b226994989874`) is too
large for GitHub.  Rebuild it from the public circuit `dqi_4b572141.kmb` (617,641,621 bytes, SHA-256
`4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52`, from Tony Li's public 32.85306 package):

```sh
R=/path/to/Qkaggler; PY=/path/to/.venv-linux/bin/python
g++ -O3 -march=native -std=c++17 -pthread -o ~/ds/dqisim $R/tools/dqisim.cpp
PYTHONPATH=$R/kickmix:$R/verifiers $PY $R/tools/dqi_export_ops.py dqi_4b572141.kmb ~/dqiw/4b57.ops --dqisim ~/ds/dqisim
sha256sum ~/dqiw/4b57.ops   # must match the hash above
```

The export needs about 1.3 GB of temporary disk for the KMX text, written next to the output.
