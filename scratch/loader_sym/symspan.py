"""Both-direction redundancy screen of an ANGLE_k family (26.12, scratch/loader_sym).

Each circuit k must map W_{k-1} -> W_k (forward traversal) and, applied again, W_k -> W_{k-1} (reverse traversal).
Every wire is simulated as a truth table over 2 x A virtual inputs: A legal addresses with the incoming word W_{k-1},
then the same addresses with W_k.  For every CCX:
  live2    the product equals an XOR of other current wires (+1) in BOTH runs: CX gates replace the CCX exactly;
  sym      the forward product is in span(1, address bits, symmetric incoming-word functions, earlier products), where
           a symmetric function is L.W_{k-1}(a) with L.(W_{k-1} xor W_k)(a) = 0 on every legal a (the same function in
           both directions, available from the incoming word by CX gates: Kirill Tymchishin's 26.12 observation);
  symlive  the forward product is in span(1, current wires, symmetric functions).
Read-only.  usage: python symspan.py FAMILY_DIR   (FAMILY_DIR holds angle_k_*.kmb and submission.npz)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from dfthcsos.scoreinfra.circuits import load_circuits, register_layout


class Span:
    def __init__(self, vecs=()):
        self.basis = {}
        for v in vecs: self.add(v)

    def reduce(self, v):
        while v:
            h = v.bit_length() - 1
            b = self.basis.get(h)
            if b is None: return v
            v ^= b
        return 0

    def add(self, v):
        v = self.reduce(v)
        if v: self.basis[v.bit_length() - 1] = v
        return v != 0


def table(bits):
    return int(''.join('1' if b else '0' for b in bits[::-1]), 2) if len(bits) else 0


def main():
    fam = Path(sys.argv[1])
    z = np.load(fam / 'submission.npz')
    words = np.asarray(z['angle_words'], np.int64)
    circuits = load_circuits(fam)
    layout = register_layout(circuits)
    A, J, brot = len(words), layout.batch_size, layout.brot
    sel = [q.id for q in layout.selection]
    wid = [[q.id for q in r] for r in layout.words]
    inw = {q for r in wid for q in r}
    addr = np.arange(A)
    maskA = (1 << A) - 1
    ones2 = (1 << (2 * A)) - 1
    tot = {'ccx': 0, 'live2': 0, 'sym': 0, 'symlive': 0}
    print(' k  ccx  sym_dim  live2  sym  symlive')
    for k, circ in enumerate(circuits):
        prev = np.zeros((A, J), np.int64) if k == 0 else words[:, (k - 1) * J:k * J]
        cur = words[:, k * J:(k + 1) * J]
        nq = circ.num_qubits
        st = [0] * nq
        for i, q in enumerate(sel):
            b = (addr >> i) & 1
            st[q] = table(np.concatenate([b, b]))
        inc_f, inc_r = [], []
        for j, reg in enumerate(wid):
            for b, q in enumerate(reg):
                f = (prev[:, j] >> b) & 1; r = (cur[:, j] >> b) & 1
                st[q] = table(np.concatenate([f, r]))
                inc_f.append(f); inc_r.append(r)
        # symmetric functions: L with L.(f xor r) = 0 on all addresses
        D = np.array([f ^ r for f, r in zip(inc_f, inc_r)], dtype=np.uint8)  # (35, A)
        # nullspace of D^T over GF(2): combos of rows summing to zero
        rows = [table(d) for d in D]
        n = len(rows)
        combos = []
        basis = {}  # pivot -> (vec, combo)
        for i, v in enumerate(rows):
            c = 1 << i
            while v:
                h = v.bit_length() - 1
                if h not in basis: break
                bv, bc = basis[h]; v ^= bv; c ^= bc
            if v: basis[v.bit_length() - 1] = (v, c)
            else: combos.append(c)
        symf = []
        for c in combos:
            g = 0
            for i in range(n):
                if (c >> i) & 1: g ^= table(inc_f[i])
            symf.append(g)
        hist = Span([maskA] + [st[q] & maskA for q in sel] + symf)
        counts = {'ccx': 0, 'live2': 0, 'sym': 0, 'symlive': 0}
        for line in str(circ).splitlines():
            p = line.split()
            if not p or p[0] in ('REGISTER', 'APPEND_TO_REGISTER', 'CZ', 'Z'):
                continue
            op = p[0]
            q = [int(t[1:]) for t in p[1:] if t[0] == 'q']
            if op == 'X': st[q[0]] ^= ones2
            elif op == 'CX': st[q[1]] ^= st[q[0]]
            elif op == 'SWAP': st[q[0]], st[q[1]] = st[q[1]], st[q[0]]
            elif op in ('HMR', 'R'): st[q[0]] = 0
            elif op == 'CCX':
                a, b, t = q
                prod = st[a] & st[b]
                counts['ccx'] += 1
                others = [v for i, v in enumerate(st) if i != t]
                if Span([ones2] + others).reduce(prod) == 0: counts['live2'] += 1
                pf = prod & maskA
                if hist.reduce(pf) == 0: counts['sym'] += 1
                if Span([maskA] + [v & maskA for v in others] + symf).reduce(pf) == 0: counts['symlive'] += 1
                hist.add(pf)
                st[t] ^= prod
            else:
                raise ValueError(f'unknown op {op} in ANGLE_{k}')
        # self-check: forward half loads W_k, reverse half loads W_{k-1}
        for j, reg in enumerate(wid):
            for b, q in enumerate(reg):
                want = table(np.concatenate([(cur[:, j] >> b) & 1, (prev[:, j] >> b) & 1]))
                assert st[q] == want, (k, j, b)
        print(f'{k:2d} {counts["ccx"]:4d} {len(symf):6d} {counts["live2"]:6d} {counts["sym"]:4d} {counts["symlive"]:7d}', flush=True)
        for key in tot: tot[key] += counts[key]
    print('total', tot)


if __name__ == '__main__':
    main()
