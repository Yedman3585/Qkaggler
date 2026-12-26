"""Anatomy of the lb = 3 chemistry loaders (30 outputs): low caches, high caches and separable products (read-only).

Address a = selection register (11 bits): low = a & 7 (q0..q2), high = a >> 3 (153 values).  Every CCX of a loader is
classified by the truth tables of its two controls over the 1,219 addresses:
  low cache   both controls depend on the low bits only (or are constant),
  high cache  both depend on the high bits only,
  product     otherwise; a factor is "separable" if it is alpha(low) xor beta(high).
Word wires (the previous batch) count as address functions like any other wire.

    python loader_anatomy.py FAMILY_DIR [--ks 0,1,5,7,11]      PYTHONPATH = kickmix : verifiers
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from dfthcsos.scoreinfra.circuits import circuit_costs, load_circuits, register_layout

N = 1219
ADDR = np.arange(N)
LB = 3
LOW, HIGH = ADDR & 7, ADDR >> 3


def set_lb(lb: int) -> None:
    global LB, LOW, HIGH
    LB, LOW, HIGH = lb, ADDR & ((1 << lb) - 1), ADDR >> lb


def table(bits) -> int:
    """Truth table as an integer: bit i = value at address i."""
    return int.from_bytes(np.packbits(np.asarray(bits, dtype=np.uint8), bitorder='little').tobytes(), 'little')


def column(v: int) -> np.ndarray:
    raw = np.frombuffer(v.to_bytes((N + 7) // 8, 'little'), dtype=np.uint8)
    return np.unpackbits(raw, bitorder='little')[:N]


def kind(v: int) -> str:
    """'c' constant, 'l' low-only, 'h' high-only, 's' separable, 'm' mixed."""
    f = column(v)
    if f.min() == f.max():
        return 'c'
    g_low = np.full(1 << LB, -1)
    ok_low = True
    for a in range(N):
        l = LOW[a]
        if g_low[l] < 0:
            g_low[l] = f[a]
        elif g_low[l] != f[a]:
            ok_low = False
            break
    if ok_low:
        return 'l'
    g_high = np.full(int(HIGH.max()) + 1, -1)
    ok_high = True
    for a in range(N):
        h = HIGH[a]
        if g_high[h] < 0:
            g_high[h] = f[a]
        elif g_high[h] != f[a]:
            ok_high = False
            break
    if ok_high:
        return 'h'
    # separable: f(h, l) = f(h, 0) ^ f(0, l) ^ f(0, 0) on every present address
    base = {}
    for a in range(N):
        base[(HIGH[a], LOW[a])] = f[a]
    f00 = base[(0, 0)]
    for a in range(N):
        h, l = HIGH[a], LOW[a]
        if base[(h, l)] ^ base[(h, 0)] ^ base[(0, l)] ^ f00:
            return 'm'
    return 's'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('family', type=Path)
    ap.add_argument('--ks', default='0,1,5,7,11')
    ap.add_argument('--lb', type=int, default=3, help='number of low address bits')
    a = ap.parse_args()
    set_lb(a.lb)
    ks = {int(k) for k in a.ks.split(',')}
    with np.load(a.family / 'submission.npz', allow_pickle=False) as z:
        words = np.asarray(z['angle_words'], dtype=np.int64)
    circuits = load_circuits(a.family)
    layout = register_layout(circuits)
    J = len(layout.words)
    selection = [q.id for q in layout.selection]
    word_ids = [[q.id for q in reg] for reg in layout.words]
    ones = (1 << N) - 1
    for cost, circuit in zip(circuit_costs(circuits), circuits):
        k = cost['k']
        if k not in ks:
            continue
        state = [0] * circuit.num_qubits
        for i, q in enumerate(selection):
            state[q] = table((ADDR >> i) & 1)
        if k >= 1:
            prev = words[:, (k - 1) * J:k * J]
            for j, reg in enumerate(word_ids):
                for b, q in enumerate(reg):
                    state[q] = table((prev[:, j] >> b) & 1)
        counts = Counter()
        for line in str(circuit).splitlines():
            parts = line.split()
            if not parts or parts[0] in ('APPEND_TO_REGISTER', 'REGISTER') or parts[0] in ('CZ', 'Z', 'NEG'):
                continue
            q = [int(p[1:]) for p in parts[1:] if p[0] == 'q']
            op = parts[0]
            if op == 'X':
                state[q[0]] ^= ones
            elif op == 'CX':
                state[q[1]] ^= state[q[0]]
            elif op == 'SWAP':
                state[q[0]], state[q[1]] = state[q[1]], state[q[0]]
            elif op in ('HMR', 'R'):
                state[q[0]] = 0
            elif op == 'CCX':
                ka, kb = kind(state[q[0]]), kind(state[q[1]])
                pair = ''.join(sorted(ka + kb))
                if set(pair) <= {'l', 'c'}:
                    counts['low cache'] += 1
                elif set(pair) <= {'h', 'c'}:
                    counts['high cache'] += 1
                else:
                    counts['product'] += 1
                    counts['product ' + pair] += 1
                counts['AND ' + kind(state[q[0]] & state[q[1]])] += 1
                state[q[2]] ^= state[q[0]] & state[q[1]]
            else:
                raise SystemExit(f'unknown op {op}')
        print(f"k {k:2d}  ccx {cost.get('toffoli', '?')}  " + '  '.join(f'{n} {c}' for n, c in sorted(counts.items())))


if __name__ == '__main__':
    main()
