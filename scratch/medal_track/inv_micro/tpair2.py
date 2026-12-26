"""List the inputs where the two T gates of 064a11bf do not cancel to a constant, and the wire values there."""
import sys
import numpy as np
import kickmix as km
from analyze_invsqrt import parse, table
from fixscreen import contexts, interpret

c = km.Circuit.from_file(sys.argv[1], format='kmb')
x_ids = [q.id for q in c.register_data['x']]
prog = parse(str(c))
ctx = contexts(prog)
xs = np.arange(1, 4097, dtype=np.uint64)
s = {}
interpret(prog, ctx, x_ids, c.num_qubits, xs, 1, set(), {209, 32706}, lambda i, st: s.__setitem__(i, list(st)))
f1, f2 = s[209][1], s[32706][1]
ex = [int(xs[k]) for k in range(len(xs)) if ((f1 ^ f2) >> k & 1) == 0]
print(len(ex), ex)
print('f_start on exceptions', [(f1 >> (x - 1)) & 1 for x in ex])
for q in range(c.num_qubits):
    v = s[32706][q]
    on = [(v >> (x - 1)) & 1 for x in ex]
    allx = bin(v & ((1 << 4096) - 1)).count('1')
    if allx and allx < 4096:
        pass
# wires at the second T that are constant except on the exceptions
mask_ex = 0
for x in ex:
    mask_ex |= 1 << (x - 1)
ones = (1 << 4096) - 1
for i in (209, 32706):
    for q in range(c.num_qubits):
        v = s[i][q]
        if v == mask_ex or v == ones ^ mask_ex:
            print('at', i, 'wire q%d' % q, 'is the exception indicator' + (' (negated)' if v != mask_ex else ''))
