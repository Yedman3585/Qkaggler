"""blockdep (26.12, medal track): phase functions of the conditional blocks of an invsqrt kmx circuit.

Generalises kozykappa's V36 "parity carry" rewrite.  A top-level `PUSH_CONDITION if b ... POP_CONDITION` block (or a
single conditional CCZ) that leaves every qubit unchanged applies the phase (-1)^(c * g) with c its condition and g a
Boolean function of the shot.  If the g of the earliest block of a set is the XOR of the others' (plus functions a CZ
or Z gives for free at that point), the earliest block can be dropped and its condition XORed into the later blocks'
conditions (records are classical and known by then).  This script simulates S random shots bit-parallel, records
g for every pure block, and reports:
  * blocks whose g is free at their own position (span of 1, live qubits and their pairwise products);
  * blocks whose g equals the g of an earlier block, or lies in the span of earlier blocks' g plus the free span.

    python blockdep.py circuit.kmx [--shots 4096] [--seed 1]
"""
from __future__ import annotations

import argparse
import re

import numpy as np

MAXX = 3133452


def parse(path):
    ops, xq = [], []
    for line in open(path):
        f = line.split()
        if not f:
            continue
        if f[0] == 'APPEND_TO_REGISTER':
            if f[2] == 'r0':
                xq.append(int(f[1][1:]))
            continue
        if f[0] == 'REGISTER':
            continue
        cond = None
        if 'if' in f:
            k = f.index('if')
            cond = int(f[k + 1][1:])
            f = f[:k]
        name = f[0]
        if name == 'Z_POW':
            ops.append((name, (int(f[1][1:]),), cond, f[2]))
            continue
        args = tuple(int(t[1:]) for t in f[1:])
        ops.append((name, args, cond, None))
    return ops, xq


def in_span(rows, g):
    """rows: (n, W) uint64, g: (W,).  Returns (in_span, mask over rows of one combination giving g)."""
    n, W = rows.shape
    M = np.concatenate([rows, g[None, :]], axis=0).copy()
    T = np.zeros((n + 1, (n + 1 + 63) // 64), np.uint64)
    for r in range(n + 1):
        T[r, r // 64] |= np.uint64(1) << np.uint64(r % 64)
    used = np.zeros(n + 1, bool)
    used[n] = True          # never pick g as a pivot
    for r in range(n):
        row = M[r]
        nz = np.nonzero(row)[0]
        if len(nz) == 0:
            continue
        w = int(nz[0])
        bit = np.uint64(1) << np.uint64(int(row[w]).bit_length() - 1)
        mask = (M[:, w] & bit) != 0
        mask[r] = False
        if mask.any():
            M[mask] ^= row
            T[mask] ^= T[r]
    if M[n].any():
        return False, None
    t = T[n]
    comb = [r for r in range(n) if (int(t[r // 64]) >> (r % 64)) & 1]
    return True, comb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx')
    ap.add_argument('--shots', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--show', type=int, default=40)
    a = ap.parse_args()
    ops, xq = parse(a.kmx)
    nq = 1 + max(max(o[1]) for o in ops if o[1] and o[0] not in ('HMR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1'))
    nb = 1 + max([o[1][1] for o in ops if o[0] == 'HMR'] + [o[1][0] for o in ops if o[0].startswith('BIT_')] +
                 [o[2] for o in ops if o[2] is not None])
    W = a.shots // 64
    rng = np.random.default_rng(a.seed)
    xs = rng.integers(1, MAXX + 1, size=a.shots)
    q = np.zeros((nq, W), np.uint64)
    for j, qq in enumerate(xq):
        bits = ((xs >> j) & 1).astype(np.uint8)
        q[qq] = np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view('>u8').ravel().astype(np.uint64)
    b = np.zeros((nb, W), np.uint64)
    ph = np.zeros(W, np.uint64)
    ones = np.full(W, ~np.uint64(0), np.uint64)

    def rand():
        return rng.integers(0, 2 ** 63, size=W, dtype=np.int64).astype(np.uint64) ^ (
            rng.integers(0, 2, size=W, dtype=np.int64).astype(np.uint64) << np.uint64(63))

    def run(seq, q, b, ph, cur, allow_rec=True):
        """Execute ops seq with base activity cur; returns (impure_flag, toffoli_expected_units)."""
        stack = [cur]
        impure = False
        tof = []
        for name, args, cond, ang in seq:
            c = stack[-1]
            if name == 'PUSH_CONDITION':
                stack.append(c & b[cond])
                continue
            if name == 'POP_CONDITION':
                stack.pop()
                continue
            act = c & b[cond] if cond is not None else c
            if name == 'X':
                q[args[0]] ^= act
            elif name == 'CX':
                q[args[1]] ^= act & q[args[0]]
            elif name == 'CCX':
                q[args[2]] ^= act & q[args[0]] & q[args[1]]
                tof.append(act)
            elif name == 'Z':
                ph ^= act & q[args[0]]
            elif name == 'CZ':
                ph ^= act & q[args[0]] & q[args[1]]
            elif name == 'CCZ':
                ph ^= act & q[args[0]] & q[args[1]] & q[args[2]]
                tof.append(act)
            elif name == 'SWAP':
                t = (q[args[0]] ^ q[args[1]]) & act
                q[args[0]] ^= t
                q[args[1]] ^= t
            elif name == 'CSWAP':
                t = (q[args[1]] ^ q[args[2]]) & act & q[args[0]]
                q[args[1]] ^= t
                q[args[2]] ^= t
                tof.append(act)
            elif name == 'NEG':
                ph ^= act
            elif name == 'R':
                impure = True
                ph ^= act & q[args[0]] & rand()
                q[args[0]] &= ~act
            elif name == 'HMR':
                impure = True
                r = rand()
                ph ^= act & q[args[0]] & r
                b[args[1]] = (b[args[1]] & ~act) | (r & act)
                q[args[0]] &= ~act
            elif name == 'BIT_INVERT':
                impure = True
                b[args[0]] ^= act
            elif name == 'BIT_STORE0':
                impure = True
                b[args[0]] &= ~act
            elif name == 'BIT_STORE1':
                impure = True
                b[args[0]] |= act
            elif name == 'Z_POW':
                impure = True
            else:
                raise ValueError(name)
        return impure, tof

    # split into top-level items: blocks (PUSH..POP at depth 0) and single ops
    items = []
    i = 0
    while i < len(ops):
        if ops[i][0] == 'PUSH_CONDITION':
            d, j = 0, i
            while True:
                if ops[j][0] == 'PUSH_CONDITION':
                    d += 1
                elif ops[j][0] == 'POP_CONDITION':
                    d -= 1
                    if d == 0:
                        break
                j += 1
            items.append(('block', i, j))
            i = j + 1
        else:
            items.append(('op', i, i))
            i += 1

    pop = lambda v: int(sum(bin(int(x)).count('1') for x in v))
    blocks = []      # (item index, op index, cond, ntof, expected cost, g vector)
    snaps = {}
    for it, (kind, i, j) in enumerate(items):
        if kind == 'op':
            name, args, cond, ang = ops[i]
            if name == 'CCZ' and cond is not None:
                snaps[it] = q.copy()
                g = q[args[0]] & q[args[1]] & q[args[2]]
                # expected cost of executing it: P(cond)
                blocks.append((it, i, (cond,), 1, pop(b[cond]) / a.shots, g.copy()))
            run([ops[i]], q, b, ph, ones)
            continue
        cond = ops[i][2]
        body = ops[i + 1:j]
        has_tof = any(o[0] in ('CCX', 'CCZ', 'CSWAP') for o in body)
        if has_tof:
            snaps[it] = q.copy()
            q2, b2, ph2 = q.copy(), b.copy(), ph.copy()
            impure, tof = run(body, q2, b2, ph2, ones.copy())
            if not impure and np.array_equal(q2, q):
                g = ph2 ^ ph
                pcond = pop(b[cond]) / a.shots
                ecost = sum(pop(t & b[cond]) for t in tof) / a.shots
                blocks.append((it, i, (cond,), len(tof), ecost, g.copy()))
        run(ops[i:j + 1], q, b, ph, ones)

    print(f'{len(ops)} ops, {len(items)} top-level items, {len(blocks)} pure conditional phase blocks with Toffolis; '
          f'expected Toffoli in them {sum(x[4] for x in blocks):.3f}')

    def free_span(qs, names=None):
        vecs = [ones.copy()]
        nm = ['1']
        live = [k for k in range(nq) if qs[k].any() and not np.array_equal(qs[k], ones)]
        for k in live:
            vecs.append(qs[k].copy())
            nm.append(f'q{k}')
        for x1 in range(len(live)):
            for x2 in range(x1 + 1, len(live)):
                vecs.append(qs[live[x1]] & qs[live[x2]])
                nm.append(f'q{live[x1]}*q{live[x2]}')
        if names is not None:
            names.extend(nm)
        return vecs

    report = []
    for k, (it, i, cond, ntof, ecost, g) in enumerate(blocks):
        names = []
        fr = np.array(free_span(snaps[it], names), np.uint64)
        is_free, comb = in_span(fr, g)
        if is_free:
            report.append((k, it, i, cond, ntof, ecost, True, [names[c] for c in comb], []))
            continue
        earlier = np.array([blocks[kk][5] for kk in range(k)], np.uint64).reshape(k, W)
        ok, comb = in_span(np.concatenate([fr, earlier], axis=0), g)
        dep = None if not ok else [c - len(fr) for c in comb if c >= len(fr)]
        same = [kk for kk in range(k) if np.array_equal(blocks[kk][5], g)]
        report.append((k, it, i, cond, ntof, ecost, False, dep, same))

    nfree = sum(r[6] for r in report)
    ndep = sum(r[7] is not None and not r[6] for r in report)
    print(f'free at their position: {nfree}; in span of earlier blocks + free: {ndep}')
    shown = 0
    for k, it, i, cond, ntof, ecost, is_free, dep, same in report:
        if is_free or dep is not None:
            if shown < a.show:
                print(f'  block {k} op {i} if b{cond[0]}: {ntof} Toffoli, expected {ecost:.3f}; '
                      f'free {is_free}; deps {dep[:12] if dep else dep}{"..." if dep and len(dep) > 12 else ""}; same {same[:6]}')
            shown += 1
    zero = sum(1 for r in report if not blocks[r[0]][5].any())
    print(f'blocks with g = 0 on the sample: {zero}')


if __name__ == '__main__':
    main()
