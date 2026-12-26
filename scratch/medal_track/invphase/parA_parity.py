"""parA_parity (26.12): record-parity carry reuse in the FIRST adder pair of 4638f8b9 (path b666), the case kozykappa's
V36 left out.

In path b666 (ops 21619-21760) the top carry c6 sits in q25 only to pay two equal sign corrections, (-1)^{b86 c7}
and (-1)^{b681 c7}, and to feed the sum bit q4.  When b86 = b681 the two corrections cancel, c6 can be added straight
into q4 (no ancilla), q25 stays free at the peak, and c0 (q27) can stay alive to the end: the b660 branch then no
longer recomputes c0 (saves 1 CCX there; expected about P(b666) / 4 = 0.127 Toffoli).

    python parA_parity.py in.kmx out.kmx      (in = 4638f8b9 kmx text)

The script checks that ops 21641-21759 are exactly the expected text before it rewrites anything.
"""
import sys

ORIG = """CX q28 q27
HMR q27 b654
CX q5 q29
CX q28 q5
CZ q5 q29 if b654
CX q28 q5
CX q5 q29
CX q7 q31
CX q35 q31
CX q7 q31
CX q35 q7
CCX q7 q31 q27
CX q35 q7
CX q7 q31
CX q35 q27
Z q27 if b81
CX q8 q0
CX q27 q0
CX q8 q0
CX q27 q8
CCX q8 q0 q34
CX q27 q8
CX q8 q0
CX q27 q34
Z q34 if b82
CX q9 q1
CX q34 q1
CX q9 q1
CX q34 q9
CCX q9 q1 q33
CX q34 q9
CX q9 q1
CX q34 q33
Z q33 if b83
CX q10 q2
CX q33 q2
CX q10 q2
CX q33 q10
CCX q10 q2 q32
CX q33 q10
CX q10 q2
CX q33 q32
Z q32 if b84
CX q11 q3
CX q32 q3
CX q11 q3
CX q32 q11
CCX q11 q3 q25
CX q32 q11
CX q11 q3
CX q32 q25
Z q25 if b85
CX q25 q12
CX q25 q4
Z q25 if b86
CZ q12 q4 if b86
Z q25 if b681
CZ q12 q4 if b681
CX q25 q4
CX q25 q12
CX q12 q4
CX q25 q4
CX q32 q25
HMR q25 b655
CX q11 q3
CX q32 q11
CZ q11 q3 if b655
CX q32 q11
CX q11 q3
CX q33 q32
HMR q32 b656
CX q10 q2
CX q33 q10
CZ q10 q2 if b656
CX q33 q10
CX q10 q2
CX q34 q33
HMR q33 b657
CX q9 q1
CX q34 q9
CZ q9 q1 if b657
CX q34 q9
CX q9 q1
CX q27 q34
HMR q34 b658
CX q8 q0
CX q27 q8
CZ q8 q0 if b658
CX q27 q8
CX q8 q0
CX q35 q27
HMR q27 b659
CX q7 q31
CX q35 q7
CZ q7 q31 if b659
CX q35 q7
CX q7 q31
HMR q35 b660
PUSH_CONDITION if b660
CX q5 q29
CX q28 q5
CCX q5 q29 q27
CX q28 q5
CX q5 q29
CX q28 q27
Z q27
CX q6 q30
CX q27 q6
CZ q6 q30
CX q27 q6
CX q6 q30
CX q28 q27
HMR q27 b661
CX q5 q29
CX q28 q5
CZ q5 q29 if b661
CX q28 q5
CX q5 q29
POP_CONDITION""".split('\n')

# parity-0 variant (b86 = b681): c0 stays in q27, c2 goes to q25, c6 is added straight into q4
P0 = """CX q7 q31
CX q35 q31
CX q7 q31
CX q35 q7
CCX q7 q31 q25
CX q35 q7
CX q7 q31
CX q35 q25
Z q25 if b81
CX q8 q0
CX q25 q0
CX q8 q0
CX q25 q8
CCX q8 q0 q34
CX q25 q8
CX q8 q0
CX q25 q34
Z q34 if b82
CX q9 q1
CX q34 q1
CX q9 q1
CX q34 q9
CCX q9 q1 q33
CX q34 q9
CX q9 q1
CX q34 q33
Z q33 if b83
CX q10 q2
CX q33 q2
CX q10 q2
CX q33 q10
CCX q10 q2 q32
CX q33 q10
CX q10 q2
CX q33 q32
Z q32 if b84
CX q11 q3
CX q32 q3
CX q11 q3
CX q32 q11
PUSH_CONDITION if b85
CZ q11 q3
Z q32
POP_CONDITION
CCX q11 q3 q4
CX q32 q4
CX q32 q11
CX q11 q3
CX q12 q4
CX q33 q32
HMR q32 b656
CX q10 q2
CX q33 q10
CZ q10 q2 if b656
CX q33 q10
CX q10 q2
CX q34 q33
HMR q33 b657
CX q9 q1
CX q34 q9
CZ q9 q1 if b657
CX q34 q9
CX q9 q1
CX q25 q34
HMR q34 b658
CX q8 q0
CX q25 q8
CZ q8 q0 if b658
CX q25 q8
CX q8 q0
CX q35 q25
HMR q25 b659
CX q7 q31
CX q35 q7
CZ q7 q31 if b659
CX q35 q7
CX q7 q31
HMR q35 b660
PUSH_CONDITION if b660
Z q27
CX q6 q30
CX q27 q6
CZ q6 q30
CX q27 q6
CX q6 q30
POP_CONDITION
CX q28 q27
HMR q27 b654
CX q5 q29
CX q28 q5
CZ q5 q29 if b654
CX q28 q5
CX q5 q29""".split('\n')

PAR = ['PUSH_CONDITION if b86', 'BIT_INVERT b1033', 'POP_CONDITION',
       'PUSH_CONDITION if b681', 'BIT_INVERT b1033', 'POP_CONDITION']
LO, HI = 21641, 21759     # inclusive op range replaced (blockdep.parse numbering)

src, dst = sys.argv[1], sys.argv[2]
lines = open(src).read().split('\n')
opline = []               # op index -> line number
for n, line in enumerate(lines):
    f = line.split()
    if not f or f[0] in ('APPEND_TO_REGISTER', 'REGISTER'):
        continue
    opline.append(n)
a, b = opline[LO], opline[HI]
seg = [l.strip() for l in lines[a:b + 1]]
assert seg == ORIG, 'op range does not match the expected 4638f8b9 text'
assert lines[opline[LO - 1]].strip() == 'Z q35 if b80' and lines[opline[HI + 1]].strip() == 'POP_CONDITION'
new = PAR + ['PUSH_CONDITION if b1033'] + ORIG + ['POP_CONDITION', 'BIT_INVERT b1033', 'PUSH_CONDITION if b1033'] \
    + P0 + ['POP_CONDITION', 'BIT_INVERT b1033'] + PAR
out = lines[:a] + new + lines[b + 1:]
open(dst, 'w').write('\n'.join(out))
print(f'replaced lines {a}-{b} ({len(seg)} ops) with {len(new)} lines; CCX in P0 {sum(l.startswith("CCX") for l in P0)}'
      f' vs ORIG {sum(l.startswith("CCX") for l in ORIG)}')
