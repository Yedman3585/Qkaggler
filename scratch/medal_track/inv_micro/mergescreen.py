"""Screen: paid HMR fix-up families that can be merged into other families (fork INVSQRT, 25.12).

An HMR of a wire holding v1(x) leaves (-1)^(b1 v1); its fix-up family pays w1 Toffolis (0.5 per condition level).
If v1 = v2 + v3 + ... + q with q in Quad(t) (span of 1, w_i, w_i w_j of the wires at a top-level moment t after
the HMR) and v2, v3, ... the measured values of other closed paid families whose blocks all run after b1 is known,
then  b1 v1 + b2 v2 + b3 v3 = (b1+b2) v2 + (b1+b3) v3 + b1 q:  XOR b1 into b2, b3 (classical bit logic, free),
apply q under b1 at t (Clifford) and drop family 1.  Saving w1, no new qubit, no new Toffoli.

fixscreen.py (23.12/25.12) tested only v1 in Quad(t) (0 of 66 on 064a11bf).  This adds the other families' values.

    python mergescreen.py CIRCUIT.kmb [--samples N] [--stride K] [--json OUT]
    PYTHONPATH = kickmix : verifiers : tools : scratch/public_1223
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import kickmix as km
from analyze_invsqrt import parse
from fixscreen import ProvSpan, contexts, families, interpret


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('circuit')
    p.add_argument('--samples', type=int, default=1024)
    p.add_argument('--stride', type=int, default=24)
    p.add_argument('--seed', type=int, default=5)
    p.add_argument('--json')
    p.add_argument('--verbose', action='store_true')
    a = p.parse_args()
    t0 = time.time()
    c = km.Circuit.from_file(a.circuit, format='kmb')
    x_ids = [q.id for q in c.register_data['x']]
    nq = c.num_qubits
    prog = parse(str(c))
    ctx = contexts(prog)
    fams = families(prog, ctx)
    paid = sorted((f for f in fams if f['weight'] > 0 and f['closed']), key=lambda f: f['hmr'])
    print(f'{len(prog)} instructions, {len(paid)} closed paid families, weight {sum(f["weight"] for f in paid):.2f}')

    max_x = 3_133_452
    rng = np.random.default_rng(a.seed)
    special = [1, 2, 3, 4, 5, 8, 15, 16, 27, 63, 64, 255, 256, 1023, 1024, 4095, 4096, max_x, max_x - 1]
    special += [4 ** k for k in range(11)] + [4 ** k - 1 for k in range(1, 11)] + [2 * 4 ** k for k in range(11)]
    special = sorted(set(s for s in special if 1 <= s <= max_x))
    rest = rng.integers(1, max_x + 1, size=a.samples - len(special) - 200)
    xs = np.array(sorted(set(special) | set(range(1, 201)) | set(int(r) for r in rest)), dtype=np.uint64)
    size = len(xs)
    ones = (1 << size) - 1
    print('sample', size)

    record = {f['hmr'] for f in paid}
    top = [i for i in range(len(prog)) if ctx[i] == () and prog[i][1] not in ('PUSH_CONDITION', 'POP_CONDITION')]
    test_at = set(top[::a.stride])
    snaps = {}
    vals = interpret(prog, ctx, x_ids, nq, xs, 1, record, test_at, lambda i, s: snaps.__setitem__(i, list(s)))
    snaps2 = {}
    vals2 = interpret(prog, ctx, x_ids, nq, xs, 2, record, test_at, lambda i, s: snaps2.__setitem__(i, list(s)))
    unstable = {i for i in snaps if snaps[i] != snaps2[i]}
    vunstable = {h for h in vals if vals[h] != vals2[h]}
    print(f'moments {len(snaps)}, outcome-dependent at {len(unstable)}; family values outcome-dependent '
          f'{len(vunstable)} ({time.time() - t0:.0f} s)')
    paid = [f for f in paid if f['hmr'] not in vunstable]
    first_block = {f['hmr']: min(f['family']) if f['family'] else f['end'] for f in paid}

    # per moment: canonical residuals of the family values modulo Quad(t), then small eliminations
    def build(vectors):
        rows = {}
        for v, prov in vectors:
            while v:
                top = v.bit_length() - 1
                r = rows.get(top)
                if r is None:
                    rows[top] = (v, prov)
                    break
                v ^= r[0]
                prov ^= r[1]
        return rows

    def reduce_full(rows, order, v, prov):
        for pbit in order:
            if v >> pbit & 1:
                r = rows[pbit]
                v ^= r[0]
                prov ^= r[1]
        return v, prov

    hits = {}
    for i in sorted(snaps):
        if i in unstable:
            continue
        pend = [f for f in paid if f['hmr'] < i and f['hmr'] not in hits]
        if not pend:
            continue
        w = snaps[i]
        wires = [k for k in range(nq) if w[k]]
        gens = [('1', ones)] + [(f'w{k}', w[k]) for k in wires]
        gens += [(f'w{k}w{l}', w[k] & w[l]) for ki, k in enumerate(wires) for l in wires[ki + 1:]]
        rows = build((v, 1 << gi) for gi, (name, v) in enumerate(gens))
        order = sorted(rows, reverse=True)
        res = {g['hmr']: reduce_full(rows, order, vals[g['hmr']], 0) for g in paid}
        if a.verbose:
            allr = build((res[g['hmr']][0], 0) for g in paid if g['hmr'] < i)
            nz = sum(1 for g in paid if g['hmr'] < i and res[g['hmr']][0] == 0)
            print(f'  moment {i}: {len(wires)} wires, Quad rank {len(rows)}, families before {sum(1 for g in paid if g["hmr"] < i)}, '
                  f'residual rank {len(allr)}, zero residuals {nz}')
        for f in pend:
            others = [g for g in paid if g is not f and first_block[g['hmr']] > f['hmr']]
            if not others:
                continue
            small = build((res[g['hmr']][0], 1 << oi) for oi, g in enumerate(others))
            v, pv = res[f['hmr']][0], 0
            sorder = sorted(small, reverse=True)
            for pbit in sorder:
                if v >> pbit & 1:
                    v ^= small[pbit][0]
                    pv ^= small[pbit][1]
            if v:
                continue
            fam_terms = [others[oi]['hmr'] for oi in range(len(others)) if pv >> oi & 1]
            # q = v_f + sum of chosen families, expressed in Quad(t)
            qprov = res[f['hmr']][1]
            for oi in range(len(others)):
                if pv >> oi & 1:
                    qprov ^= res[others[oi]['hmr']][1]
            q_terms = [gens[gi][0] for gi in range(len(gens)) if qprov >> gi & 1]
            hits[f['hmr']] = {'moment': i, 'families': fam_terms, 'q_terms': q_terms}
    print(f'screen done ({time.time() - t0:.0f} s)')
    got = [f for f in paid if f['hmr'] in hits]
    print(f'families removable on the sample: {len(got)} of {len(paid)}, weight {sum(f["weight"] for f in got):.2f}')
    for f in got:
        h = hits[f['hmr']]
        print(f"  HMR [{f['hmr']}] q{f['qubit']} b{f['bit']} w {f['weight']:.2f} -> moment {h['moment']}, "
              f"families {h['families']}, q terms {len(h['q_terms'])}: {' '.join(h['q_terms'][:10])}")
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({'hits': {str(k): v for k, v in hits.items()},
                       'paid': [{k: f[k] for k in ('hmr', 'qubit', 'bit', 'weight', 'end')} for f in paid]}, fh)


if __name__ == '__main__':
    main()
