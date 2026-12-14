# GF(2^12) multiplier primitive probe

`tools/dqi_gf12_multiplier_probe.py` compares kickmix multiplication with a
reversible construction using the 42-term bilinear formula from
`tools/dqi_decode/gf4096_tower42.py`. The experiment computes
`target ^= lhs*rhs`, optionally controlled, using reusable parity and product
ancillas. Product and input parities are uncomputed with CCX/CX gates.

| implementation | controlled | qubits | static Toffoli | basis cases passed |
| --- | --- | ---: | ---: | ---: |
| kickmix | no | 36 | 63 | 144 |
| tower42 naive | no | 39 | 84 | 144 |
| kickmix | yes | 49 | 75 | 288 |
| tower42 naive | yes | 41 | 168 | 288 |

The checks use nonzero initial target, restore inputs, and test both control
values on all input basis pairs. They do not directly verify ancilla cleanup,
phase behavior under superposition, full decoder score, or official DQI
acceptance. The construction uncomputes ancillas syntactically, but it has not
yet been integrated into a decoder.

The naive controlled implementation saves 8 qubits for an isolated primitive
but more than doubles static Toffolis. The net full-circuit impact depends on
peak workspace overlap and execution counts: do not project the eight-qubit
saving directly onto the decoder. Test a measurement-based cleanup design or
a controlled bilinear decomposition before considering integration.

## Measurement-based cleanup

The probe now also implements the same tower42 products with `init_and` /
`del_and` measurement cleanup. On the local Linux kickmix runtime:

| implementation | controlled | qubits | static Toffoli | sampled cases |
| --- | --- | ---: | ---: | ---: |
| kickmix | no | 36 | 63 | 656 |
| tower42 HMR | no | 39 | 42 | 656 |
| kickmix | yes | 49 | 75 | 800 |
| tower42 HMR | yes | 41 | 84 | 800 |

Each case checks values, control, sampled phase and zero scratch, including all
basis pairs and 512 fixed-seed random input pairs. These are sampled circuit
checks, not an exhaustive phase proof, and do not include the DQI verifier.
The HMR scheme cuts controlled Toffolis from 168 to 84 while retaining Q=41;
it remains 9 Toffolis above the kickmix controlled primitive in isolation.
Whether it saves peak qubits or improves the full DQI score remains untested.

## Small decoder integration

The optional `--tower42` path replaces the two controlled EEA multiplication
call sites, retaining all other reference operations. For `m=31, n=6, b=12`,
compact counters and halting, 30 iterations, both circuits passed the same
256-shot official screen (`seed=7, log2_delta=0`). The control used Q=332,
static T=130,889; tower42 also used Q=332, static T=135,713 (+3.69%).
This is an unfavorable toy result, not proof about the full decoder. Full-scale
KMB construction and official verification remain outstanding.

Run under Linux with the project kickmix module:

```
python tools/dqi_gf12_multiplier_probe.py --out runs/gf12-multiplier-probe/report.json
```
