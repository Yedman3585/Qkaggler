"""Dirty wires at the end of a candidate circuit (snapshot before its last instruction) over sampled x."""
import sys
import numpy as np
import kickmix as km
from analyze_invsqrt import SPEC, parse, table
from fixscreen import contexts, interpret

c = km.Circuit.from_file(sys.argv[1], format='kmb')
x_ids = [q.id for q in c.register_data['x']]
prog = parse(str(c))
ctx = contexts(prog)
print('last instructions:', prog[-3:])
rng = np.random.default_rng(1)
xs = np.unique(np.concatenate([np.arange(1, 5000), rng.integers(1, SPEC.max_x + 1, 20000)]).astype(np.uint64))
n = len(xs)
s = {}
last = len(prog) - 1
interpret(prog, ctx, x_ids, c.num_qubits, xs, 1, set(), {last}, lambda i, st: s.__setitem__(i, list(st)))
st = s[last]
xset = set(x_ids)
for q in range(c.num_qubits):
    v = st[q]
    if q in xset:
        k = x_ids.index(q)
        want = table((xs >> np.uint64(k)) & np.uint64(1))
        v ^= want
    if v:
        idx = [int(xs[j]) for j in range(n) if v >> j & 1]
        kk = sorted(set(int(np.floor(np.log(x) / np.log(4))) for x in idx))
        print('dirty q%d on %d of %d sampled x, k values %s, first x %s' % (q, len(idx), n, kk, idx[:8]))
