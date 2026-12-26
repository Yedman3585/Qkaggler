"""Emit a k-flag erasure segment from a DP plan dump and splice it into 064a11bf (scratch, 25.12, fork INVSQRT BLOCK).

usage: gen_end.py base.kmx START plan.dump out.kmx
  base.kmx : the full circuit (text kmx); ops [START, end) are replaced (START = 32829 for 064a11bf: q24..q30 hold
             the 7 k-flags, q22 q23 q31..q35 are zero, x is restored).  The conditional global phase 'if b340' at the
             end of the original segment is re-emitted.
  plan.dump: from erase_dp4d -dump (pre-order: N depth Wbasis debt pay MOVE).

Model (same as erase_dp4.cpp): class masks (bit 0 = k in {0,1}, bit c-1 = class c), ONE = 0x3FF, E10 = 0x200 =
x20 xor x21.  Every phase the plan pays is emitted exactly: atoms (CCZ circuits) + a free residual (Z / CZ / global).
"""
import sys
import itertools

NB = 10
NV = 1 << NB
ONE = NV - 1
E10 = 1 << 9
XW = {i: i for i in range(22)}          # x bit i lives on q_i
FLAG_WIRES = [24, 25, 26, 27, 28, 29, 30]
FREE0 = [22, 23, 31, 32, 33, 34, 35]
BIT_BASE = 3000                         # fresh classical bits


def topbit(v):
    return v.bit_length() - 1


def cls_of_k(ks):
    m = 0
    for k in ks:
        m |= 1 << (0 if k <= 1 else k - 1)
    return m


def show(v):
    return '{' + ','.join(('01' if b == 0 else str(b + 1)) for b in range(NB) if v >> b & 1) + '}'


# ---------------------------------------------------------------- GF(2) helpers
def rref(gens):
    piv = {}
    for g in gens:
        while g:
            p = topbit(g)
            if p in piv:
                g ^= piv[p]
            else:
                piv[p] = g
                break
    ps = sorted(piv, reverse=True)
    for p in ps:
        for q in ps:
            if q != p and piv[q] >> p & 1:
                piv[q] ^= piv[p]
    return [piv[p] for p in sorted(piv, reverse=True)]


def reduce(basis, v):
    for b in basis:
        if v >> topbit(b) & 1:
            v ^= b
    return v


def span(gens):
    s = {0}
    for g in gens:
        if g not in s:
            s |= {x ^ g for x in s}
    return s


# ---------------------------------------------------------------- atom model
def digit_sets(maxs=3):
    out = []
    for m in range(1, 1 << 9):
        S = [i + 2 for i in range(9) if m >> i & 1]
        if len(S) > maxs:
            continue
        f = sum(1 if d == 10 else 2 for d in S)
        for sg in range(1 << len(S)):
            z = lo = 0
            for c in range(1, 11):
                zero = below = False
                for t, i in enumerate(S):
                    s = sg >> t & 1
                    if i > c and s:
                        zero = True
                    if i == c and not s:
                        zero = True
                    if i < c:
                        below = True
                bit = 1 << (0 if c == 1 else c - 1)
                if zero:
                    continue
                if below:
                    z |= bit
                else:
                    lo |= bit
            out.append((S, sg, z, lo, f))
    return out


SSETS = digit_sets()


class Model:
    """atoms and free set for an alive span W (list of masks, must contain ONE)."""

    def __init__(self, Wbasis):
        self.W = rref(list(Wbasis) + [ONE, E10])
        S1 = sorted(span(self.W))
        self.S1 = S1
        P2 = {}
        for a in S1:
            for b in S1:
                P2.setdefault(a & b, (a, b))
        self.P2 = P2
        self.F = rref(S1 + list(P2))
        best = {}

        def add(v, c, rec):
            r = reduce(self.F, v)
            if r and (r not in best or c < best[r][0]):
                best[r] = (c, rec, v)
        P3 = {}
        for p, (a, b) in P2.items():
            for c in S1:
                P3.setdefault(p & c, (a, b, c))
        for v, (a, b, c) in P3.items():
            add(v, 1, ('p3', a, b, c))
        for p, (a, b) in P2.items():
            for q, (c, d) in P2.items():
                add(p & q, 2, ('p4', a, b, c, d))
        rM = {ONE: (0, ('one',))}
        for a in S1:
            if a not in (0, ONE):
                rM.setdefault(a, (1, ('lin', a)))
        for p, (a, b) in P2.items():
            for l in S1:
                m = p ^ l
                if m not in rM:
                    rM[m] = (2, ('linprod', l, a, b))
        for S, sg, z, lo, f in SSETS:
            for m, (r, mrec) in rM.items():
                if m == 0 or m & z:
                    continue
                c = max(0, f + r - 2)
                add(m & lo, c, ('dig', tuple(S), sg, m, mrec))
        self.atoms = best

    def decompose(self, e):
        """min-cost list of atom recipes whose values sum to e modulo F; returns (cost, [(value, recipe)])."""
        target = reduce(self.F, e)
        dist = {0: (0, None, None)}
        frontier = [0]
        # Dijkstra with small integer costs
        import heapq
        pq = [(0, 0)]
        while pq:
            c, v = heapq.heappop(pq)
            if dist[v][0] < c:
                continue
            if v == target:
                break
            for r, (ca, rec, val) in self.atoms.items():
                w = reduce(self.F, v ^ r)
                nc = c + ca
                if w not in dist or nc < dist[w][0]:
                    dist[w] = (nc, v, (val, rec))
                    heapq.heappush(pq, (nc, w))
        out = []
        v = target
        while v != 0:
            c, prev, item = dist[v]
            out.append(item)
            v = prev
        return dist[target][0], out

    def free_decompose(self, t):
        """express t in F as linear part (mask in S1) + list of products (a, b); returns (lin, [(a,b)])."""
        # basis over generators: S1 basis vectors and pairwise products of basis vectors of span(W)
        gens = []
        for b in self.W:
            gens.append((b, ('lin', b)))
        for a, b in itertools.combinations_with_replacement(self.W, 2):
            gens.append((a & b, ('prod', a, b)))
        # Gaussian elimination with provenance
        piv = {}
        for v, rec in gens:
            prov = [rec]
            while v:
                p = topbit(v)
                if p in piv:
                    v ^= piv[p][0]
                    prov = prov + piv[p][1]
                else:
                    piv[p] = (v, prov)
                    break
        v = t
        used = []
        while v:
            p = topbit(v)
            assert p in piv, 'residual %s not free' % show(t)
            v ^= piv[p][0]
            used += piv[p][1]
        # cancel duplicates (mod 2)
        cnt = {}
        for rec in used:
            cnt[rec] = cnt.get(rec, 0) ^ 1
        lin = 0
        prods = []
        for rec, c in cnt.items():
            if not c:
                continue
            if rec[0] == 'lin':
                lin ^= rec[1]
            else:
                prods.append((rec[1], rec[2]))
        return lin, prods


# ---------------------------------------------------------------- circuit emitter
class Emitter:
    def __init__(self):
        self.lines = []
        self.alive = {}            # wire -> mask (k-function)
        self.free = list(FREE0)
        self.nbits = 0
        self.depth_bits = {}

    def emit(self, s):
        self.lines.append(s)

    def newbit(self):
        b = BIT_BASE + self.nbits
        self.nbits += 1
        return b

    def take(self):
        return self.free.pop(0)

    def give(self, w):
        assert w not in self.free
        self.free.insert(0, w)

    # express a mask as XOR of alive wires (+ ONE, + E10)
    def combo(self, t):
        items = [(m, ('w', w)) for w, m in self.alive.items()] + [(ONE, ('one',)), (E10, ('e10',))]
        piv = {}
        for v, rec in items:
            prov = [rec]
            while v:
                p = topbit(v)
                if p in piv:
                    v ^= piv[p][0]
                    prov = prov + piv[p][1]
                else:
                    piv[p] = (v, prov)
                    break
        v = t
        used = []
        while v:
            p = topbit(v)
            if p not in piv:
                raise ValueError('mask %s not in alive span' % show(t))
            v ^= piv[p][0]
            used += piv[p][1]
        cnt = {}
        for rec in used:
            cnt[rec] = cnt.get(rec, 0) ^ 1
        return [rec for rec, c in cnt.items() if c]

    def load(self, t, wire):
        """XOR the k-function t into wire (which must be outside the combo)."""
        ops = []
        for rec in self.combo(t):
            if rec[0] == 'w':
                assert rec[1] != wire
                ops.append('CX q%d q%d' % (rec[1], wire))
            elif rec[0] == 'one':
                ops.append('X q%d' % wire)
            else:
                ops.append('CX q20 q%d' % wire)
                ops.append('CX q21 q%d' % wire)
        for o in ops:
            self.emit(o)
        return ops

    def unload(self, ops):
        for o in reversed(ops):
            self.emit(o)

    def put(self, t):
        w = self.take()
        ops = self.load(t, w)
        return w, ops

    def release(self, w, ops):
        self.unload(ops)
        self.give(w)

    # ---- free phases
    def global_phase(self):
        w = self.take()
        self.emit('X q%d' % w)
        self.emit('Z q%d' % w)
        self.emit('X q%d' % w)
        self.give(w)

    def phase_lin(self, t):
        for rec in self.combo(t):
            if rec[0] == 'w':
                self.emit('Z q%d' % rec[1])
            elif rec[0] == 'one':
                self.global_phase()
            else:
                self.emit('Z q20')
                self.emit('Z q21')

    def phase_prod(self, a, b):
        ca, cb = self.combo(a), self.combo(b)

        def wires(rec):
            if rec[0] == 'w':
                return [('q', rec[1])]
            if rec[0] == 'one':
                return [('1',)]
            return [('q', 20), ('q', 21)]
        la = [x for r in ca for x in wires(r)]
        lb = [x for r in cb for x in wires(r)]
        # (sum la)(sum lb) = sum over pairs; collect mod 2
        cnt = {}
        for x in la:
            for y in lb:
                key = tuple(sorted([x, y]))
                cnt[key] = cnt.get(key, 0) ^ 1
        glob = 0
        for key, c in cnt.items():
            if not c:
                continue
            x, y = key
            if x == ('1',) and y == ('1',):
                glob ^= 1
            elif x == ('1',) or y == ('1',):
                z = y if x == ('1',) else x
                self.emit('Z q%d' % z[1])
            elif x == y:
                self.emit('Z q%d' % x[1])
            else:
                self.emit('CZ q%d q%d' % (x[1], y[1]))
        if glob:
            self.global_phase()

    # ---- digit ancilla t = not p_j (j < 10): CCX(not x_2j, not x_2j+1, t)
    def digit_anc(self, j):
        w = self.take()
        a, b = 2 * j, 2 * j + 1
        self.emit('X q%d' % a)
        self.emit('X q%d' % b)
        self.emit('CCX q%d q%d q%d' % (a, b, w))
        self.emit('X q%d' % b)
        self.emit('X q%d' % a)
        return w

    def digit_anc_free(self, j, w):
        bit = self.newbit()
        a, b = 2 * j, 2 * j + 1
        self.emit('HMR q%d b%d' % (w, bit))
        self.emit('X q%d' % a)
        self.emit('X q%d' % b)
        self.emit('CZ q%d q%d if b%d' % (a, b, bit))
        self.emit('X q%d' % b)
        self.emit('X q%d' % a)
        self.give(w)

    def phase_factors(self, fw):
        """(-1)^(product of the values on wires fw) for wires holding 0/1 values; MBU for the intermediate ANDs."""
        n = len(fw)
        if n == 0:
            self.global_phase()
            return
        if n == 1:
            self.emit('Z q%d' % fw[0])
            return
        if n == 2:
            self.emit('CZ q%d q%d' % (fw[0], fw[1]))
            return
        if n == 3:
            self.emit('CCZ q%d q%d q%d' % tuple(fw))
            return
        # AND the first two into a scratch wire, recurse, erase it by MBU (fix-up CZ of its factors)
        s = self.take()
        self.emit('CCX q%d q%d q%d' % (fw[0], fw[1], s))
        self.phase_factors([s] + fw[2:])
        bit = self.newbit()
        self.emit('HMR q%d b%d' % (s, bit))
        self.emit('CZ q%d q%d if b%d' % (fw[0], fw[1], bit))
        self.give(s)

    def pay_atom(self, val, rec):
        kind = rec[0]
        if kind == 'p3':
            ws = [self.put(t) for t in rec[1:4]]
            self.emit('CCZ q%d q%d q%d' % tuple(w for w, _ in ws))
            for w, ops in reversed(ws):
                self.release(w, ops)
        elif kind == 'p4':
            ws = [self.put(t) for t in rec[1:5]]
            self.phase_factors([w for w, _ in ws])
            for w, ops in reversed(ws):
                self.release(w, ops)
        elif kind == 'dig':
            S, sg, m, mrec = rec[1], rec[2], rec[3], rec[4]
            loaded = []
            fw = []
            # the M factor
            if mrec[0] == 'lin':
                w, ops = self.put(m)
                loaded.append((w, ops, None))
                fw.append(w)
            elif mrec[0] == 'linprod':
                l, a, b = mrec[1], mrec[2], mrec[3]
                w = self.take()
                ops = self.load(l, w)
                wa, oa = self.put(a)
                wb, ob = self.put(b)
                self.emit('CCX q%d q%d q%d' % (wa, wb, w))
                loaded.append((w, ops, (wa, oa, wb, ob, l)))
                fw.append(w)
            # digit factors
            digs = []
            single = None
            nondig = [d for d in S if d != 10]
            if len(S) == 1 and S[0] != 10 and mrec[0] == 'lin':
                single = S[0]
            if single is not None:
                j = single
                a, b = 2 * j, 2 * j + 1
                if sg & 1:   # p_j * M = (x_a + x_b + x_a x_b) M
                    self.emit('CCZ q%d q%d q%d' % (a, b, fw[0]))
                    self.emit('CZ q%d q%d' % (a, fw[0]))
                    self.emit('CZ q%d q%d' % (b, fw[0]))
                else:        # not p_j * M
                    self.emit('X q%d' % a)
                    self.emit('X q%d' % b)
                    self.emit('CCZ q%d q%d q%d' % (a, b, fw[0]))
                    self.emit('X q%d' % b)
                    self.emit('X q%d' % a)
            else:
                for t, d in enumerate(S):
                    s = sg >> t & 1
                    if d == 10:
                        w = self.take()
                        ops = ['CX q20 q%d' % w, 'CX q21 q%d' % w] + ([] if s else ['X q%d' % w])
                        for o in ops:
                            self.emit(o)
                        digs.append((w, ops, None))
                        fw.append(w)
                    else:
                        w = self.digit_anc(d)
                        if s:
                            self.emit('X q%d' % w)
                        digs.append((w, None, (d, s)))
                        fw.append(w)
                self.phase_factors(fw)
                for w, ops, info in reversed(digs):
                    if info is None:
                        self.unload(ops)
                        self.give(w)
                    else:
                        d, s = info
                        if s:
                            self.emit('X q%d' % w)
                        self.digit_anc_free(d, w)
            # release M
            for w, ops, extra in reversed(loaded):
                if extra is None:
                    self.release(w, ops)
                else:
                    wa, oa, wb, ob, l = extra
                    # erase w = l + a b by MBU: fix-up (-1)^(l + ab) = Z(l) * CZ(a,b)
                    bit = self.newbit()
                    # w currently holds l ^ (a & b) loaded via ops (CX/X from alive wires) + CCX; erase CCX part by MBU
                    self.unload(ops)            # w now holds a&b
                    self.emit('HMR q%d b%d' % (w, bit))
                    self.emit('CZ q%d q%d if b%d' % (wa, wb, bit))
                    self.give(w)
                    self.release(wb, ob)
                    self.release(wa, oa)
        else:
            raise ValueError(kind)

    def pay(self, model, e):
        """pay exactly the phase function e (as k-function) given the alive model."""
        cost, items = model.decompose(e)
        total = 0
        for val, rec in items:
            self.pay_atom(val, rec)
            total ^= atom_value(val, rec)
        resid = e ^ total
        lin, prods = model.free_decompose(resid)
        if lin:
            self.phase_lin(lin)
        for a, b in prods:
            self.phase_prod(a, b)
        return cost


def atom_value(val, rec):
    """exact k-function phase produced by a recipe (not reduced)."""
    kind = rec[0]
    if kind == 'p3':
        return rec[1] & rec[2] & rec[3]
    if kind == 'p4':
        return rec[1] & rec[2] & rec[3] & rec[4]
    if kind == 'dig':
        S, sg, m = rec[1], rec[2], rec[3]
        for SS, s2, z, lo, f in SSETS:
            if tuple(SS) == tuple(S) and s2 == sg:
                return m & lo
    raise ValueError(rec)


# ---------------------------------------------------------------- plan reader
def read_plan(path):
    toks = []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        node = {'depth': int(p[1]), 'W': [int(x, 16) for x in p[2].split(',')], 'debt': int(p[3], 16),
                'pay': int(p[4], 16), 'move': p[5]}
        if p[5] == 'M':
            node['f'], node['u'] = int(p[6], 16), int(p[7], 16)
        elif p[5] == 'H':
            node['g'] = int(p[6], 16)
        toks.append(node)
    pos = [0]

    def build():
        n = toks[pos[0]]
        pos[0] += 1
        if n['move'] == 'M':
            n['c0'] = build()
            n['c1'] = build()
        elif n['move'] == 'H':
            n['c'] = build()
        return n
    root = build()
    assert pos[0] == len(toks)
    return root


# ---------------------------------------------------------------- tree emission
def run_node(em, node, debt_exact):
    """emit the subtree; debt_exact = the exact pending phase function (mask)."""
    W = rref(node['W'])
    alive_span = rref(list(em.alive.values()) + [ONE, E10])
    assert alive_span == W, ('alive span mismatch', [show(v) for v in alive_span], [show(v) for v in W])
    model = Model(W)
    e = node['pay']
    if node['move'] == 'L':
        em.pay(model, debt_exact)
        return
    em.pay(model, e)
    rest = debt_exact ^ e
    if node['move'] == 'H':
        g = node['g']
        # find a, b in span with reduce(W, a&b) == reduce(W, g)
        target = reduce(rref(W + [E10]), g)
        Ws = sorted(span(rref(W + [E10])))
        pair = None
        for a in Ws:
            for b in Ws:
                if reduce(rref(W + [E10]), a & b) == target and (a & b):
                    pair = (a, b)
                    break
            if pair:
                break
        a, b = pair
        wa, oa = em.put(a)
        wb, ob = em.put(b)
        w = em.take()
        em.emit('CCX q%d q%d q%d' % (wa, wb, w))
        em.release(wb, ob)
        em.release(wa, oa)
        em.alive[w] = a & b
        run_node(em, node['c'], rest)
        return
    # measure: pay the free residual so that the carried debt is exactly u
    f, u = node['f'], node['u']
    resid = rest ^ u
    lin, prods = model.free_decompose(resid)
    if lin:
        em.phase_lin(lin)
    for a, b in prods:
        em.phase_prod(a, b)
    # make one wire hold exactly f, the others span W'
    Wp = rref(node['c0']['W'])
    Wpe = rref(Wp + [ONE, E10])
    wires = list(em.alive)
    # coefficient of f: value v in W; v in Wp or v in f + Wp
    def has_f(v):
        return reduce(Wpe, v) != 0
    cand = [w for w in wires if has_f(em.alive[w])]
    w0 = cand[0]
    for w in cand[1:]:
        em.emit('CX q%d q%d' % (w0, w))
        em.alive[w] ^= em.alive[w0]
    # now w0 holds f + (element of Wp); cancel the Wp part using the other wires
    delta = em.alive[w0] ^ f
    assert reduce(Wpe, delta) == 0
    others = {w: m for w, m in em.alive.items() if w != w0}
    saved = em.alive
    em.alive = others
    ops = em.load(delta, w0)
    em.alive = saved
    em.alive[w0] = f
    bit = em.newbit()
    em.emit('HMR q%d b%d' % (w0, bit))
    del em.alive[w0]
    em.give(w0)
    state = (dict(em.alive), list(em.free))
    # branch 1: debt u ^ f
    em.emit('PUSH_CONDITION if b%d' % bit)
    run_node(em, node['c1'], u ^ f)
    em.emit('POP_CONDITION')
    assert not em.alive, em.alive
    em.alive, em.free = dict(state[0]), list(state[1])
    em.emit('BIT_INVERT b%d' % bit)
    em.emit('PUSH_CONDITION if b%d' % bit)
    run_node(em, node['c0'], u)
    em.emit('POP_CONDITION')
    em.emit('BIT_INVERT b%d' % bit)
    assert not em.alive, em.alive


def main():
    base, start, planf, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    lines = open(base).read().splitlines()
    head = []
    nop = 0
    for line in lines:
        p = line.split()
        if p and p[0] not in ('APPEND_TO_REGISTER', 'REGISTER'):
            if nop == start:
                break
            nop += 1
        head.append(line)
    root = read_plan(planf)
    em = Emitter()
    flags = {24: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 25: [0, 1, 2, 3], 26: [0, 1, 2, 3, 4, 5, 6, 7], 27: [6, 7, 8],
             28: [0, 1, 2, 3, 4, 7, 8], 29: [0, 1, 2], 30: [2, 3, 4, 5, 6, 7, 8]}
    for w, ks in flags.items():
        em.alive[w] = cls_of_k(ks)
    # q24 = not e10: erase for free (x20 xor x21 xor 1)
    em.emit('CX q20 q24')
    em.emit('CX q21 q24')
    em.emit('X q24')
    del em.alive[24]
    em.free.append(24)
    run_node(em, root, 0)
    # conditional global phase from the original segment (Z on a |1> wire if b340)
    w = em.take()
    em.emit('X q%d' % w)
    em.emit('Z q%d if b340' % w)
    em.emit('X q%d' % w)
    em.give(w)
    with open(out, 'w') as fh:
        fh.write('\n'.join(head + em.lines) + '\n')
    print('emitted %d ops, bits used %d, wires free at end %s' % (len(em.lines), em.nbits, sorted(em.free)))


if __name__ == '__main__':
    main()
