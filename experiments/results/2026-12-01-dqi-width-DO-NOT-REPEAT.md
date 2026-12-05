# DO NOT REPEAT — already checked (не повторять, уже проверено)

## The 900-qubit public DQI cannot be brought to 890 by renumbering or a local patch

**Verdict:** all 900 qubits are non-zero at the same time, so renaming qubits
saves nothing, and the use above 890 is spread over the whole decoding phase.
Reducing the width needs changes in the circuit generator.

Input: `dqi.kmb` of the public "33.40300" set (SHA-256 prefix `3bfc0146`;
900 declared qubits).  Calibration: milestone `dqi.kmb` (890 declared).

```bash
python tools/dqi_occupancy.py CIRCUIT.kmb --threshold 890   # needs g++, ~30 s
```

Method: the circuit is interpreted on 256 cases from the verifier's own
sampler, counting qubits that are not zero on all of them.  This is a lower
bound on qubits in use.  Self-tests passed on both circuits (syndrome and
ancillas restored, phase correct).

| | newest public | milestone |
| --- | ---: | ---: |
| Declared qubits | 900 | 890 |
| Peak non-zero qubits | 900 | 890 |
| Instructions with more than 890 non-zero | 5,998,108 (7.1%) | |

For the newest circuit, the excursions above 890 form 356 segments (merged
within 20,000 instructions) between 42% and 99.8% of the instruction stream;
267 of them reach 900, and 110,932 of the 318,962 static Toffoli-like gates lie
inside segments.

### What this does not exclude

A different register layout or subroutine in the generator (not available to
us), or trading some of the Toffoli savings for width there.  We did not
identify which subroutines the segments belong to: this circuit carries no
section tags.
