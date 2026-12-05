# B. DQI failure budget — IN PROGRESS, TAKEN (занято: Altynkhan + Claude)

The measurements below are done and do not need repeating.

Input: public milestone `dqi.kmb`, SHA-256
`175a61e31f5ac33e2869c2d945caf194c12e1011a50588855e71546b16042099`
(matches `data/MANIFEST.sha256`, label `final`).

## Official local verification (default salt, all 102,400 shots, passed)

| Quantity | Value |
| --- | ---: |
| Score | 309,448,968,241 |
| Qubits | 890 (840 of them are the 70 x 12 syndrome register) |
| Mean / max Toffolis | 327,946 / 332,642 |
| Value / phase failures | 0 / 0 |
| Repetition factor R | 1.1913 |
| Wall time here | 2 min 24 s |

## Price of failures

Toffoli saving needed to break even, from the verifier's own bound:

| Failures in 102,400 shots | 1 | 10 | 25 | 50 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saving needed | 0.46% | 3.07% | 5.90% | 9.30% | 14.21% |

One ancilla qubit fewer is worth 0.22%.

## Which test cases are rare

The error weight k is concentrated near the maximum: mean 31.05 of 35,
`P(k<=21) = 1.9e-4` (about 20 shots), `P(k<=23) = 1.8e-3`, `P(k=35) = 2.8%`.
So low weights are the rare cases; the maximum weight is not rare.

## Static Toffoli by tagged section

`python tools/profile_dqi.py` (about one minute).

| Section | Toffoli | Share |
| --- | ---: | ---: |
| extract + unextract (without inversions) | 132,744 | 39.9% |
| outer + unouter | 83,008 | 25.0% |
| synthesis + unsynthesis | 64,921 | 19.5% |
| scan | 44,297 | 13.3% |
| finish + unfinish | 7,336 | 2.2% |
| GF inversions inside extract | 336 | 0.1% |
| total | 332,642 | |

## Not yet known

Which step counts or guard widths in the decoder can be cut, and how many
failures each cut causes.  That needs the circuit's generator source; `NOTICE`
names Kaggle dataset `syed3000/vqcc-own-circuit-portfolio` (Apache-2.0).
No saving has been demonstrated.

## That dataset does not build the milestone decoder (checked 2026-12-01)

The downloaded `syed3000/vqcc-own-circuit-portfolio` (its README says v17, a
28.71 stack; 18/18 checksums OK) has an 890-qubit `dqi.kmb` with SHA-256
`a31716fa...`, 356,981 mean Toffolis (its README) and 359,597 static.  The
milestone circuit has 327,946 mean and 332,642 static.  The dataset circuit has
no `INFO_TAG` sections, and none of the milestone's tag names (nor `INFO_TAG`
itself) occurs in the 639 source and text files of `dqi_generator`.  Its other
two circuits are also behind the milestone (invsqrt 72,440 at 43 qubits;
chemistry 295.0M).  B still needs the source of the milestone decoder; `NOTICE`
also names Atakan Aldemir and Areeb Ali.

Reproduce the first two tables with
`tools/start_dqi_probe.ps1` and the official verifier.
