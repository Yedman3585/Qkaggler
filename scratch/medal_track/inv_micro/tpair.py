"""Check whether the two unconditional T gates of 064a11bf (ops 210 and 32707) act on the same function of x."""
import sys
import numpy as np
import kickmix as km
from analyze_invsqrt import parse, table
from fixscreen import contexts, interpret

c = km.Circuit.from_file(sys.argv[1], format='kmb')
x_ids = [q.id for q in c.register_data['x']]
prog = parse(str(c))
ctx = contexts(prog)
for k in (209, 210, 32706, 32707):
    print(k, prog[k][:5])
max_x = 3_133_452
xs = np.arange(1, max_x + 1, dtype=np.uint64)
snaps = {}
for lo in range(0, max_x, 1 << 18):
    part = xs[lo:lo + (1 << 18)]
    s = {}
    interpret(prog, ctx, x_ids, c.num_qubits, part, 1, set(), {209, 32706}, lambda i, st: s.__setitem__(i, list(st)))
    n = len(part)
    ones = (1 << n) - 1
    f1 = s[209][1]          # wire q1 at the first T (analyzer index 209)
    f2 = s[32706][1]        # wire q1 at the second T (analyzer index 32706)
    same = bin(~(f1 ^ f2) & ones).count('1')
    print(lo, n, 'f_start==f_end on', same, 'of', n)
