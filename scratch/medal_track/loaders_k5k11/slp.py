"""Symbolic straight-line program of a loader: every wire as an XOR of atoms (selection bits s0..s10, incoming
word bits z<j>_<b>, constant 1, Toffoli results t<n>).  For every Toffoli prints the atoms of its two controls that
are Toffoli results or word bits (the 'higher-order' ingredients), and where its result ends up.

    python slp.py K.kmx [--only-higher]
"""
import argparse
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sched import parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx')
    ap.add_argument('--only-higher', action='store_true')
    a = ap.parse_args()
    regs, ops = parse(a.kmx)
    sel = regs['selection']
    wr = [regs[n] for n in sorted((n for n in regs if n.startswith('word_')), key=lambda s: int(s[5:]))]
    nq = max(1 + max(max(q) for _, q in ops if q), 46)
    wire = [frozenset() for _ in range(nq)]
    for i, q in enumerate(sel):
        wire[q] = frozenset([f's{i}'])
    for j, reg in enumerate(wr):
        for b, q in enumerate(reg):
            wire[q] = frozenset([f'z{j}_{b}'])
    kinds = {}
    tid = 0
    erased = {}
    for n, (op, q) in enumerate(ops):
        if op == 'X':
            wire[q[0]] = wire[q[0]] ^ {'1'}
        elif op == 'CX':
            wire[q[1]] = wire[q[1]] ^ wire[q[0]]
        elif op == 'SWAP':
            wire[q[0]], wire[q[1]] = wire[q[1]], wire[q[0]]
        elif op in ('HMR', 'R'):
            erased[n] = wire[q[0]]
            wire[q[0]] = frozenset()
        elif op == 'CCX':
            xa, xb = wire[q[0]], wire[q[1]]
            ta = sorted(x for x in xa if x.startswith('t')) 
            tb = sorted(x for x in xb if x.startswith('t'))
            za = sorted(x for x in xa if x.startswith('z'))
            zb = sorted(x for x in xb if x.startswith('z'))
            name = f't{tid}'
            tid += 1
            higher = any(kinds.get(x) == 'P' for x in ta + tb) or za or zb
            # classify: cache if both controls have only s-high atoms + caches
            lowsel = {'s0', 's1', 's2'}
            def is_high(s):
                return all((x.startswith('s') and x not in lowsel) or x == '1' or (x.startswith('t') and kinds.get(x) == 'H') for x in s)
            kind = 'H' if is_high(xa) and is_high(xb) else 'P'
            kinds[name] = kind
            if not a.only_higher or (kind == 'P' and higher):
                def show(s, ts, zs):
                    tp = [x for x in ts if kinds.get(x) == 'P']
                    return f'{len(s)} atoms, products {tp}, words {zs}'
                print(f'{n:6d} {name:5s} {kind}  q{q[0]}: {show(xa, ta, za)} | q{q[1]}: {show(xb, tb, zb)} -> q{q[2]}')
            wire[q[2]] = wire[q[2]] ^ {name}
    # products whose result was erased rather than kept in a word wire
    print('final word wires: product atoms kept per wire:')
    for j, reg in enumerate(wr):
        for b, q in enumerate(reg):
            ps = sorted((x for x in wire[q] if x.startswith('t') and kinds.get(x) == 'P'), key=lambda s: int(s[1:]))
            other = sorted(x for x in wire[q] if not x.startswith('t'))
            print(f'  word{j} bit{b} q{q}: {len(ps)} products, other atoms {other}')


if __name__ == '__main__':
    main()
