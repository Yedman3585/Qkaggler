"""Medal track: move the paid fix-up of HMR q25 b630 (064a11bf, instruction 21315) to a CZ-only phase later.

The family (CZ/Z/CCZ under b630) costs 0.5 Toffoli per shot; fixscreen.py found that the measured value equals
1+w5+w6+w14+w28+w5w14+w5w28+w6w28+w14w26+w14w28 before instruction 21342 ("X q31").  Sample-based; the exact
simulator must confirm.    python patch_fix21315.py IN.kmx OUT.kmx
"""
import sys

src, out = sys.argv[1], sys.argv[2]
lines = open(src).read().splitlines()
assert lines[21338] == 'HMR q25 b630' and lines[21339] == 'PUSH_CONDITION if b630', lines[21338:21340]
assert lines[21348] == 'POP_CONDITION' and lines[21347] == 'CCZ q27 q5 q28' and lines[21365] == 'X q31'
block = ['PUSH_CONDITION if b630', 'NEG', 'Z q5', 'Z q6', 'Z q14', 'Z q28',
         'CZ q5 q14', 'CZ q5 q28', 'CZ q6 q28', 'CZ q14 q26', 'CZ q14 q28', 'POP_CONDITION']
new = lines[:21339] + lines[21349:21365] + block + lines[21365:]
open(out, 'w').write('\n'.join(new) + '\n')
print('wrote', out, len(lines), '->', len(new), 'lines')
