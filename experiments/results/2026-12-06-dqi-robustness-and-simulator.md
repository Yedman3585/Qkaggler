# DQI: fast simulator and failure rates of the public 900-qubit decoders (6 December)

## Tool: `tools/dqisim.cpp` (validated against the official verifier)

A bit-parallel classical simulator of the DQI kmx circuits.  Every shot is a basis state, so values, classical
bits and the phase bit are exact: 64 shots per word, 1,024 per pass, 14 threads.  It also does per-Toffoli
implication statistics (`--stats`, ranked by `tools/dqi_stats.py`).  `tools/dqi_shots.py` uses the official
verifier code for the tables and shots, and to verify a circuit on given shots.

```bash
g++ -O3 -march=native -std=c++17 -pthread -o dqisim tools/dqisim.cpp
python tools/dqi_shots.py tables tables.bin            # PYTHONPATH = kickmix + verifiers
./dqisim compile dqi.kmx dqi.ops                       # kmx text from kickmix Circuit.to_file(..., format='kmx')
./dqisim run dqi.ops tables.bin 1024000 101 --fails fails.txt [--stats stats.bin] [--stress]
```

Speed: 102,400 shots in 36 s with about 1.6 GB of RAM.  The official verifier needs about 9 GB, and two parallel
runs crashed the 11 GB WSL VM.

Validation on the same 2,048 official shots (`4b572141`):
* value and phase errors are 0 in both;
* mean Toffoli per shot: official 316,140 / 316,138 / 316,131 over three simulator seeds, dqisim 316,122 to
  316,147 over five;
* the semantics were pinned on tiny circuits in `km.Simulator`.  PUSH_CONDITION takes its condition when pushed.
  Only executed gates are counted.  HMR overwrites its bit and flips the phase by q*b.  A conditional HMR that does
  not run leaves the bit alone.  `R` of a qubit holding 1 randomises the phase.

## Public 900-qubit decoders

`4b572141` (Tony Li) is in Aaron Flouro's bundle.  goodpjw2008's published rewrites applied to it reproduce:
* `6f78ecdd`: 10 rewrites (8 zero-test positions 17-24, evgendvorkin's CCZ, ozertuu's deleted CCZ);
* `b183c793`: 13 rewrites (plus logiclab's positions 13-15).

Both match byte for byte.  The frontier `3fb3bafb` is konrad's, from the Syed line.

Public multi-salt receipts (atlas of pablodiegoo) give failed shots per 102,400:
* `3fb3bafb`: 1, 1, 1, 1, 2;
* `b183c793`: 1, 1, 1, 2, 1, 0;
* `6f78ecdd`: 0 on six salts.

So the public-board 305.02e9 of `3fb3bafb` was a clean draw; on a private draw it should lose about 0.5% of DQI.

## Result: the cuts add no failures; the failures belong to the base decoder

The same 1,024,000 shots (dqisim sampler, seed 101) were run through all four circuits:

| Circuit | Failed shots (value / phase) | Mean Toffoli per shot | vs `4b572141` |
| --- | ---: | ---: | ---: |
| `4b572141` (base) | 4 / 0 | 316,131.82 | |
| `6f78ecdd` (10 cuts) | 4 / 0 | 316,122.82 | -9.0 |
| `b183c793` (13 cuts) | 4 / 2 | 316,121.32 | -10.5 |
| `3fb3bafb` (frontier) | 4 / 0 | 316,112.49 | -19.3 |

* The 4 failures are the same shots in all four circuits: indices 24442, 322943, 803759 and 896076, with weights
  k = 33, 17, 34 and 32.  They are failures of the base decoder, not of the cuts.
* Only `b183c793` adds failures: 2 phase errors at k = 31 and 33.  That is about 0.2 extra failed shots per
  evaluation, or about +0.09% of DQI cost, for 1.5 Toffolis per shot (0.0005%).  logiclab's three extra cuts do not
  pay.
* `3fb3bafb` is the best of the four: 19.3 fewer Toffolis per shot than the base and no added failure.
* Exact official shots: `dqi_shots.py official-shots` reproduces the 102,400 shots `verify()` draws for a file and
  salt.  On the default salt of `3fb3bafb`, dqisim fails shot 26903 (k = 28), as the official receipt does (1 value
  error).  The other three circuits fail the same shot on those inputs.
* Why the public receipts looked different (`3fb3bafb` 1,1,1,1,2 against `6f78ecdd` 0 on six salts): the shots
  depend on the file's SHA-256, so every circuit gets its own draw.  Those receipts compare different inputs, not
  different decoders.

The base failure rate is 4 per 1,024,000 here (0.4 per evaluation, 95% interval 0.11 to 1.0).  The public receipts
give 10.8 base failures in 17 evaluations (b183's extra removed).  Pooled, about 0.55 per evaluation.

Cost of k failed shots, from the official bound: +0.459% for 1, +0.850% for 2, +1.202% for 3.  For a Poisson count
with mean lambda, E[R]/R0 - 1 is 0.091% at 0.2, 0.264% at 0.6 and 0.428% at 1.0.  So `3fb3bafb` should average about
+0.25% above its zero-failure score on the private draw, and every public 900-qubit decoder of this line carries the
same risk.

**Decision:** keep `3fb3bafb`.  None of the public variants is safer, and `b183c793` is worse.

## The decoder gives up on k <= 17 (by design)

Stress mode (k uniform in 0..35, 1,024,000 shots of `6f78ecdd`) fails every shot with k = 1..17 (value error) and
half of the k = 0 shots (phase).  For k = 18..35 it failed 5 of about 511,000 shots (at k = 20, 23, 26, 31 and 33).
Under the official weights P(k <= 17) = 7.7e-7, or 0.079 failed shots per evaluation (+0.036% of cost).  The rest
of the base failure rate (about 2.5e-6 per shot) is rare failures at k >= 18.  Removing all base failures would gain
at most about 0.25% of DQI cost (+0.03 overall).  Not a priority.

## DO NOT REPEAT: no circuit-level Toffoli lever is left in the frontier DQI

All of these were checked on `3fb3bafb` / `6f78ecdd` with `dqisim --stats` and `tools/dqi_stats.py`:

* **Implication cuts** (CCX -> CX, CCZ -> CZ, deleting gates that never fire).  On 1,024,000 official shots of
  `6f78ecdd`, 3,514 rewrites were never violated, but together they save only 18.75 Toffolis per shot (0.006%).
  That is about what `3fb3bafb` already took (19.3 per shot against the base).  The next candidates (a chain of
  `CCX q613 ...` near op 52.18M, at 1.0 per shot each) fail 1 or 2 times per million shots, so they cost more than
  they save.
* **Measurement-based uncompute** (`CCX a b t` with t == a&b before it -> `HMR t -> m; CZ a b if m`, exact).  On
  307,200 shots of `3fb3bafb`: 0 candidates.  Every uncompute is already done by measurement.
* **Width:** closed on 2026-12-01 (`2026-12-01-dqi-width-DO-NOT-REPEAT.md`); all 900 qubits are live at once.

Gains in DQI now need changes in the generator: register layout or width, or the decoder's arithmetic.  They cannot
come from patching the emitted circuit.
