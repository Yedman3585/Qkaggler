# 10 December: gate check for a narrower DQI decoder — no-go (не повторять)

Question (user: "давай, делай проверку DQI"): can a decoder with about 15 fewer qubits (900 -> 885) at equal Toffolis be
built?  That is the whole step to 34.  From 33.63168, 34 needs (Q/900)^2 (T/T0) <= 0.9679.  So 885 qubits needs T <= T0
+ 0.1%, 880 qubits <= +3.6k, 870 qubits <= +11k, 852 qubits (the information floor plus 12) <= +25k.
**Verdict: no-go.**  Every phase of the decoder reaches 900, and 41% of the Toffolis run at 885 or more live qubits.

Data: Tony Li's stage build of `4b572141` (WSL `~/dqiw/4b57.ops`, stage ranges `4b57.kmx.ranges.json`; `d856de9b` has the
same decoder).  Exact liveness: `~/ds/dqilive 4b57.ops tables.bin 5 live_4b57` (2,048 shots, 6 s).  Toffoli positions:
`tof_idx_4b57.txt` (318,972 static).  Scripts (session scratch `dqi/`): `stagewidth.py`, `segwidth.py`, `scanlive.py`.

## Width budget by phase (840 = the syndrome information)

| Phase | Static Toffolis | Live min / median / max | Toffolis at live >= 885 | >= 876 |
| --- | ---: | --- | ---: | ---: |
| forward synthesis (to field 2) | 94,105 | 840 / 864 / 900 | 24,442 | 59,359 |
| converter forward | 32,771 | 840 / 888 / 900 | 11,627 | 22,393 |
| scan (4,023 positions) | 44,265 | 890 / 890 / 900 | 44,265 | 44,265 |
| converter return | 24,052 | 840 / 867 / 900 | 6,672 | 15,472 |
| field 3 -> field 4 | 14,264 | 852 / 882 / 900 | 4,104 | 11,261 |
| decoder return | 109,515 | 840 / 877 / 900 | 40,741 | 52,036 |
| **total** | 318,972 | | **131,851 (41%)** | 212,478 at >= 870 (67%) |

* **The scan** runs at a constant base of 890 plus the 10 AND-chain ancillas.
  * All 890 base qubits are written by the converter forward and erased in the converter return, except 46 that live
    until field 3 -> 4 or the decoder return.  So the scan holds about 50 qubits of converter garbage on top of the 840
    bits of (locator, value polynomial).
  * The chain is at its floor (8 December: freeing one chain ancilla costs at least 0.5 Toffoli a position, 2k a shot,
    against 702 a qubit).
  * A cap of 885 would mean a converter that keeps at most 35 garbage qubits through the scan, rebuilt with
    recomputation in both directions.
* **The other five phases** also reach 900.  Their workspace above 840 is 24-50 qubits at the median and 60 at the peaks:
  * GF(2^12) products with in-place operand forms;
  * the ~240-Toffoli GF(2^24) division of each return node;
  * converter temporaries.
  A narrower division is far more expensive: a Fermat or Itoh-Tsujii inverse costs thousands of Toffolis.
* **The lineage's own price.**  ThemBones' milestone at 890 qubits needed 327,946 Toffolis against 316,112 at 900
  (+11.8k for 10 qubits).  34 needs 885 at equal T, or 870 at +11k.  That is 15-20 qubits better than the milestone at
  the same Toffolis, i.e. a new decoder algorithm.  The only buildable source, Syed's D70, is 357k at 890.

## Toffolis only, at 900 qubits

34 needs about -10.2k Toffolis (3.2%).  Every priced lever is far below that:
* the return division at about 150 instead of 240 on 34 nodes: about -3k, at most +0.1 overall, and it means rewriting
  recovered native KMX;
* the gauge: at most -770, +0.027;
* the scan, the rank-42 products and the r+2 evaluation points are at their bounds (8-9 December).

## Conclusion for the 34 target

All three tracks are now gated:
* chemistry: loaders at their counting bounds, own pipeline 21.4 mHa;
* invsqrt: END accuracy gains 0, 35 qubits >= +31 Toffolis;
* DQI: width saturated in every phase, Toffoli levers <= +0.1.

34 is not reachable with the levers we can see.  The realistic ceiling of our own work is about +0.1 on top of 33.632.
