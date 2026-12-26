"""Width profile of an invsqrt circuit: where all Q wires are live, and whether a wire is affinely redundant there.

Read-only; reuses the bit-parallel interpreter of invprofile.py (one integer bit per sampled x, random HMR outcomes).
Per instruction: live = number of wires that are non-zero on some sample.  On every maximal segment with live = Q it
reports the length, the Toffoli weight inside, and (at up to --probes points per segment) the GF(2) affine rank of the
Q wire values: rank < Q + 1 means some wire is an affine function of the others there (free to drop with CNOTs).

    python widthprof.py CIRCUIT.kmb [--samples N] [--probes P] [--json OUT]
    PYTHONPATH = kickmix : verifiers : tools : scratch/public_1223
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import kickmix as km
from analyze_invsqrt import SPEC, TOFFOLI_LIKE, parse, table
from invprofile import interpret


def snapshots(program, x_ids, nq, xs, seed, want):
    """Re-run the interpreter and return the wire values right after each instruction index in `want`."""
    size = len(xs); ones = (1 << size) - 1
    rng = np.random.default_rng(seed)
    state = [0] * nq
    for i, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(i)) & np.uint64(1))
    bits, stack, out = {}, [ones], {}
    want = set(want)
    for idx, (number, op, q, b, angle, condition) in enumerate(program):
        mask = stack[-1] if condition is None else stack[-1] & bits.get(condition, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask)
        elif op == 'POP_CONDITION':
            stack.pop()
        elif op == 'CX':
            state[q[1]] ^= state[q[0]] & mask
        elif op == 'CCX':
            state[q[2]] ^= state[q[0]] & state[q[1]] & mask
        elif op == 'X':
            state[q[0]] ^= mask
        elif op in ('SWAP', 'CSWAP'):
            a, c = q[-2], q[-1]
            d = (state[a] ^ state[c]) & mask
            if op == 'CSWAP':
                d &= state[q[0]]
            state[a] ^= d; state[c] ^= d
        elif op in ('HMR', 'R'):
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[q[0]] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        if idx in want:
            out[idx] = list(state)
    return out, ones


def affine_rank(vals, ones):
    rows = [v for v in vals] + [ones]
    basis = []                       # list of (pivot_bit, row)
    for r in rows:
        for p, br in basis:
            if (r >> p) & 1:
                r ^= br
        if r:
            p = r.bit_length() - 1
            basis.append((p, r))
    return len(basis)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit', type=Path)
    ap.add_argument('--samples', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--probes', type=int, default=3)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    circuit = km.Circuit.from_file(str(a.circuit), format='kmb')
    x_ids = [q.id for q in circuit.register_data['x']]
    nq = circuit.num_qubits
    program = parse(str(circuit))
    rng = np.random.default_rng(a.seed)
    edges = [v for k in range(22) for v in ((1 << k) - 1, 1 << k, (1 << k) + 1)]
    edges += list(range(1, 257)) + list(range(SPEC.max_x - 255, SPEC.max_x + 1))
    xs = np.unique(np.array([v for v in edges if 1 <= v <= SPEC.max_x]
                            + rng.integers(1, SPEC.max_x + 1, size=a.samples).tolist(), dtype=np.uint64))
    rows = interpret(program, x_ids, nq, xs, a.seed)
    lives = [r[2] for r in rows]
    # live count holds over pseudo-instructions: carry the last value
    last = 0
    for i, l in enumerate(lives):
        if l is None:
            lives[i] = last
        else:
            last = l
    full = [i for i, l in enumerate(lives) if l >= nq]
    segs = []
    for i in full:
        if segs and i == segs[-1][1] + 1:
            segs[-1][1] = i
        else:
            segs.append([i, i])
    tofw = np.array([r[1] if r[0] in TOFFOLI_LIKE else 0.0 for r in rows])
    probe_idx = []
    for s, e in segs:
        n = min(a.probes, e - s + 1)
        probe_idx += sorted(set(int(v) for v in np.linspace(s, e, n)))
    snaps, ones = snapshots(program, x_ids, nq, xs, a.seed, probe_idx)
    hist = np.bincount(np.array(lives), minlength=nq + 1)
    print(f'{a.circuit.name}: {len(xs)} inputs, {len(program)} instructions, Q {nq}')
    print('instructions by live width:', {w: int(hist[w]) for w in range(nq - 4, nq + 1)})
    print(f'{len(segs)} segments with all {nq} wires live, {len(full)} instructions, '
          f'Toffoli weight inside {tofw[full].sum():.2f}')
    out = []
    for s, e in segs:
        ranks = [affine_rank(snaps[i], ones) for i in probe_idx if s <= i <= e]
        rec = dict(start=s, end=e, n=e - s + 1, toffoli=round(float(tofw[s:e + 1].sum()), 3), ranks=ranks)
        out.append(rec)
    out.sort(key=lambda r: -r['n'])
    for r in out[:25]:
        print(f"  ops {r['start']:6d}-{r['end']:6d}  n {r['n']:5d}  Toffoli {r['toffoli']:8.2f}  affine ranks {r['ranks']}")
    print('segments with an affinely redundant wire (rank < Q+1):', sum(1 for r in out if min(r['ranks']) < nq + 1))
    if a.json:
        a.json.write_text(json.dumps(dict(hist=hist.tolist(), segments=out), indent=1))


if __name__ == '__main__':
    main()
