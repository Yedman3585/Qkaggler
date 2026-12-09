"""Width-aware rescheduling of an invsqrt circuit (exact liveness from invsim --live).
Units: single ops outside conditions, whole top-level PUSH..POP blocks.  Dependencies: read/write conflicts on qubits and
classical bits (read-read and diagonal-diagonal sharing commute).  Each unit has a static rise r (extra live qubits while
it runs) and delta (change of the live count), because a qubit's own write order is kept.
Greedy list scheduling: run units that do not raise the width first, allocate as late as possible.
    resched.py inv.iops live.bin CAP [out_order.npy]"""
import struct, sys, heapq
import numpy as np
ops_path, live_path, CAP = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(ops_path, 'rb') as f:
    n, nq, nb, w = struct.unpack('<QIII', f.read(20)); xq = struct.unpack(f'<{w}I', f.read(4 * w))
    rec = np.frombuffer(f.read(), dtype=np.dtype([('code', 'u1'), ('cond', 'u1'), ('zc', 'u1'), ('pad', 'u1'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4'), ('ang', '<u8')]))
live = np.fromfile(live_path, np.uint8).reshape(n, 2)
X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_, BINV_, BS0_, BS1_, NEG_, PUSH_, POP_, ZPOW_ = range(17)
code = rec['code'].astype(int); A = rec['a'].astype(int); B = rec['b'].astype(int); C = rec['c'].astype(int)
cond = rec['cond'].astype(int); cbit = rec['cb'].astype(int)

def rw(i):
    k = code[i]; a, b, c = A[i], B[i], C[i]
    R, W, Rb, Wb = [], [], [], []
    if k == X_: W = [a]
    elif k == CX_: R, W = [a], [b]
    elif k == CCX_: R, W = [a, b], [c]
    elif k in (Z_, ZPOW_): R = [a]
    elif k == CZ_: R = [a, b]
    elif k == CCZ_: R = [a, b, c]
    elif k == SWAP_: W = [a, b]
    elif k == CSWAP_: R, W = [a], [b, c]
    elif k == R_: W = [a]
    elif k == HMR_: W, Wb = [a], [b]
    elif k in (BINV_, BS0_, BS1_): Wb = [a]
    if cond[i]: Rb = [cbit[i]]
    return R, W, Rb, Wb

def targets(i):
    k = code[i]
    return {X_: [A[i]], R_: [A[i]], HMR_: [A[i]], CX_: [B[i]], CCX_: [C[i]], SWAP_: [A[i], B[i]], CSWAP_: [B[i], C[i]]}.get(k, [])

# ---- units
units = []          # list of (first op, last op)
i = 0
while i < n:
    if code[i] == PUSH_:
        d, j = 0, i
        while True:
            if code[j] == PUSH_: d += 1
            elif code[j] == POP_: d -= 1
            if d == 0: break
            j += 1
        units.append((i, j)); i = j + 1
    else:
        units.append((i, i)); i += 1
U = len(units)
state = np.zeros(nq, bool); state[list(xq)] = True
rise = np.zeros(U, int); delta = np.zeros(U, int)
uR, uW, uRb, uWb = [], [], [], []
width_orig = np.zeros(U, int)
for u, (s, e) in enumerate(units):
    R, W, Rb, Wb = set(), set(), set(), set()
    T = set()
    for i in range(s, e + 1):
        r, ww, rb, wb = rw(i); R |= set(r); W |= set(ww); Rb |= set(rb); Wb |= set(wb); T |= set(targets(i))
    R -= W; Rb -= Wb
    uR.append(R); uW.append(W); uRb.append(Rb); uWb.append(Wb)
    T = sorted(T)
    before = int(sum(state[q] for q in T)); tot0 = int(state.sum())
    mx = before
    for i in range(s, e + 1):
        for t, q in enumerate(targets(i)):
            state[q] = bool(live[i, t] & 1)
        mx = max(mx, int(sum(state[q] for q in T)))
    rise[u] = mx - before; delta[u] = int(sum(state[q] for q in T)) - before
    width_orig[u] = tot0 - before + mx
print(f'{n} ops, {U} units; original peak {width_orig.max()}, units at peak {np.sum(width_orig == width_orig.max())}, units > {CAP}: {np.sum(width_orig > CAP)}')
assert not state[[q for q in range(nq) if q not in xq]].any()

# ---- dependencies
preds = [[] for _ in range(U)]
last_w, readers = {}, {}
last_wb, readers_b = {}, {}
for u in range(U):
    ps = set()
    for q in uR[u]:
        if q in last_w: ps.add(last_w[q])
    for q in uW[u]:
        if q in last_w: ps.add(last_w[q])
        ps.update(readers.get(q, ()))
    for b in uRb[u]:
        if b in last_wb: ps.add(last_wb[b])
    for b in uWb[u]:
        if b in last_wb: ps.add(last_wb[b])
        ps.update(readers_b.get(b, ()))
    ps.discard(u); preds[u] = list(ps)
    for q in uR[u]: readers.setdefault(q, []).append(u)
    for q in uW[u]: last_w[q] = u; readers[q] = []
    for b in uRb[u]: readers_b.setdefault(b, []).append(u)
    for b in uWb[u]: last_wb[b] = u; readers_b[b] = []
succ = [[] for _ in range(U)]
npred = np.zeros(U, int)
for u in range(U):
    for p in preds[u]: succ[p].append(u)
    npred[u] = len(preds[u])

# ---- greedy schedule
W0 = len(xq)
cur = W0
ready_free = []    # rise == 0 and delta <= 0 : key (delta, u)
ready_alloc = []   # others : key u
def push(u):
    if rise[u] == 0 and delta[u] <= 0: heapq.heappush(ready_free, (delta[u], u))
    else: heapq.heappush(ready_alloc, u)
for u in range(U):
    if npred[u] == 0: push(u)
order, wid = [], []
over = []
while ready_free or ready_alloc:
    if ready_free:
        _, u = heapq.heappop(ready_free)
    else:
        # earliest allocation that fits the cap; else the earliest one
        tmp = []
        u = None
        while ready_alloc:
            v = heapq.heappop(ready_alloc)
            if cur + rise[v] <= CAP: u = v; break
            tmp.append(v)
            if len(tmp) > 200: break
        for v in tmp:
            if u is None: u = v; continue
            heapq.heappush(ready_alloc, v)
        if u is not None and tmp and u in tmp: pass
    w_during = cur + rise[u]
    if w_during > CAP: over.append(u)
    order.append(u); wid.append(w_during)
    cur += delta[u]
    for s2 in succ[u]:
        npred[s2] -= 1
        if npred[s2] == 0: push(s2)
assert len(order) == U, (len(order), U)
wid = np.array(wid)
print(f'greedy (cap {CAP}): peak {wid.max()}, units over cap {len(over)}, final live {cur}')
over_ops = sorted(units[u][0] for u in over)
if over_ops:
    import itertools
    groups = []
    for k, g in itertools.groupby(enumerate(over_ops), key=lambda t: t[1] - t[0] * 0):
        pass
    # cluster by gaps < 50 ops
    cl = [[over_ops[0]]]
    for o in over_ops[1:]:
        if o - cl[-1][-1] < 50: cl[-1].append(o)
        else: cl.append([o])
    print(f'{len(cl)} clusters of over-cap units (original op index):')
    print('  ' + ', '.join(f'{c[0]}-{c[-1]}({len(c)})' for c in cl[:200]))
if len(sys.argv) > 4:
    np.save(sys.argv[4], np.array([units[u] for u in order]))
