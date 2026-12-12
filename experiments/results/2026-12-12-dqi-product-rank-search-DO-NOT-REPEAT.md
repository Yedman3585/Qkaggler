# 12–13 December: lower-rank multiplication formulas for DQI (option A) — flip-graph search (не повторять)

The user chose option A from the DQI research note: a direct tensor-rank search for cheaper bilinear multiplication.
* First target: GF(2^12) at rank 41, starting from the rank-42 tower.
* Rule: "Если за 2 часа процессорного времени результата нет, закрываем".
  * Read as 2 hours of wall-clock time on 14 of the 16 cores.
* Later targets, if wanted: GF(2^24) (99) and the K x GF(2^24) product (70).

Tools are in `tools/dqi_rank/` (WSL work directory `~/dqirank`):
* `flip.cpp`: bilinear flip graph (Kauers–Moosbauer flips, group reductions, plus transitions) with a kick mode.
* `qflip.cpp`: the same for quadratic (AND-count) formulas.
* `mkstart.py`, `mktower.py`, `mkkl.py`, `mkquad.py`, `mkd16.py`, `d16blocks.py`, `d16id.py`: tensors and starts.
* `verify_scheme.py`, `qverify.py`: independent Python checks.
* Launchers: `setup.sh`, `bench.sh`, `bench_kick.sh`, `probe12.sh`, `run12.sh`, `run24.sh`, `rund16.sh`, `runkl.sh`.

## 1. Literature

* Nothing below 42 is published for GF(2^12).
* The newest table (Cotardo–Zullo, arXiv 2605.12295, symmetric rank over GF(2)) stops at n = 10:
  * n = 8: 16–24;
  * n = 9: 18–30;
  * n = 10: 20–33.
* Its upper ends are the tower values, so towers are the best known.
* Chengu Wang's lower-bound paper (arXiv 2603.07280) leaves extension-field multiplication open.

## 2. Calibration of the search

The 10 December `flip12` was only a 1-second probe from 42 and a 3-minute probe from the schoolbook start
(110–118), with incomplete moves.

| Field | Start | Plain walk, 150 s | Kick mode, 120 s | Known |
| --- | --- | ---: | ---: | ---: |
| GF(2^5) | schoolbook 25 | 13 | — | 13 |
| GF(2^6) | schoolbook 36 | 15 (1 of 4 runs) | — | 15 |
| GF(2^7) | schoolbook 49 | 25 | 22 (5 of 6 runs) | 22 |
| GF(2^8) | schoolbook 64 | 35 | 31–34 | 24 (tower) |

* The plain walk cannot leave the rank-42 tower scheme.
  * The scheme has no flips at all.
  * Every plus transition is undone within about 5 flips: 23M flips and 5M plus transitions per minute, rank never
    above 43 or 44, whatever the rank limit (2–16).
* Kick mode fixes this: K plus transitions in a row, then F flips without reductions, then a descent with reductions.
  It visits millions of distinct rank-42 schemes.

## 3. Results

All runs used kick mode.  Every best scheme was re-verified exactly; none went below its start.

| Target | Start | Runs | Distinct schemes at the start rank | Best |
| --- | --- | --- | ---: | ---: |
| GF(2^12) bilinear | 8 rank-42 tower bases | 12 workers, 7,200 s (2 stopped at 1,800 s to free cores) | about 133M (sum; counters cap at 20M per worker, 2 workers capped) | 42 |
| GF(2^24) bilinear | GF(16)^6 tower, 99 | 2 workers, 6,300 s | 1.90M + 1.45M | 99 |
| K x K^2, (k u0, k u1) | 7 GF(8) points x 12 = 84 | bilinear 4,500 s; quadratic 4,500 s | 171k; 36k | 84 |
| public D16 map | public 70-term formula | 2 quadratic workers, 5,000 s | 3 and 4 | 70 |

* The rank-42 walk spends most of its time at 43 and comes back to 42 by different routes.  It never found a
  reduction to 41.
* The D16 formula is isolated: in 5,000 s the walk met only 3–4 distinct 70-term formulas.

## 4. Quadratic formulas and the public "70"

**The public 70-term formula is not bilinear.**  The D16 formula (`d16/inputs_70.tsv`, `outputs_70.tsv`) multiplies
linear forms of all 36 input wires.  With x, y, z the three 12-bit groups:
* out1 = A(x, z) + B1(x, y);
* out2 = C(y, z) + B3(x, y);
* there are no x*x, y*y or z*z terms.

`d16id.py` checks two facts:
* A and C are K-products up to change of basis: the algebra A_e0^-1 A_x is commutative and contains a root of 0x1053.
* B1 is not of the form A(x, L y) (and B3 is not C(y, L3 x)).

For a single product, quadratic formulas showed no gain.  Starting from optimal bilinear schemes, qflip ran 150 s
with 2 seeds each:
* GF(2^6) stays at 15;
* GF(2^7) stays at 22;
* GF(2^12) stays at 42.

Their savings come from fusing products that share an operand (z*x and z*y), not from cheaper single products.

A naive start for D16 built from two K-products could not be made: B1 and B3 are not of the form A(x, L1 y) and
C(y, L3 x).  The K x K^2 one-by-two product (a shared factor k times two field elements) is the clean analogue.  It
stays at 2 x 42 = 84 in both the bilinear and the quadratic search.  So the public saving (70 against 84) comes from
the specific D16 map, and the search does not reach it from a generic start.

## 5. Verdict

**Option A is closed under the agreed rule.**  No exactly verified scheme came out below 42 for GF(2^12), 99 for
GF(2^24), 84 for K x K^2 or 70 for the D16 map.

* This is not a proof that 41 does not exist.
  * The kick search finds the optima up to n = 7.
  * At n = 8 it reaches only 31 from the schoolbook start, against the tower's 24.
  * So it shows only that there is no 41 near the tower schemes.
* The division price 267 = 42 + 56 + 70 + 99 stays.
* Single products gain nothing from quadratic formulas.  The only saving we saw is the fusion of products that share
  an operand (the public 70), which the search cannot rediscover from a generic start.
* Do not rerun the flip search on these targets.
