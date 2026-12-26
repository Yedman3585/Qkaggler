"""Non-x wires that are nonzero at a given op of an invsqrt circuit, described as functions of x (k = floor(log4 x))."""
import sys
import numpy as np
import kickmix as km
from analyze_invsqrt import SPEC, parse, table
from fixscreen import contexts, interpret

c = km.Circuit.from_file(sys.argv[1], format='kmb')
at = int(sys.argv[2])
x_ids = [q.id for q in c.register_data['x']]
prog = parse(str(c))
ctx = contexts(prog)
print('op', at, prog[at][:4], 'context', ctx[at])
rng = np.random.default_rng(1)
xs = np.unique(np.concatenate([np.arange(1, 70000), rng.integers(1, SPEC.max_x + 1, 30000)]).astype(np.uint64))
n = len(xs)
s = {}
interpret(prog, ctx, x_ids, c.num_qubits, xs, 1, set(), {at}, lambda i, st: s.__setitem__(i, list(st)))
st = s[at]
kx = np.floor(np.log2(xs.astype(np.float64)) / 2).astype(int)
xbits = {q: table((xs >> np.uint64(j)) & np.uint64(1)) for j, q in enumerate(x_ids)}
for q in range(c.num_qubits):
    v = st[q]
    isx = q in xbits
    if isx and v == xbits[q]:
        continue
    if not v and not isx:
        continue
    on = np.array([(v >> j) & 1 for j in range(n)], dtype=bool)
    desc = []
    for k in range(11):
        sel = kx == k
        if sel.any():
            fr = on[sel].mean()
            desc.append('k%d:%s' % (k, '1' if fr == 1 else '0' if fr == 0 else '%.2f' % fr))
    print('q%d%s' % (q, ' (x wire, differs)' if isx else ''), ' '.join(desc))
