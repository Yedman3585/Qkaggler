"""Map of classically conditioned instructions in an invsqrt circuit (read-only).

    python condmap.py CIRCUIT.kmb [--show N]
    PYTHONPATH = kickmix : verifiers : tools

Prints: instruction counts, how classical bits are made and used, and the conditioned blocks (maximal runs under
one condition context) with their Toffoli-like content.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import kickmix as km
from analyze_invsqrt import TOFFOLI_LIKE, parse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('circuit')
    p.add_argument('--show', type=int, default=12)
    a = p.parse_args()
    c = km.Circuit.from_file(a.circuit, format='kmb')
    prog = parse(str(c))
    print('qubits', c.num_qubits, 'instructions', len(prog))
    print('ops', dict(Counter(op for _, op, *_ in prog)))
    stack = []                      # condition bits pushed
    made = defaultdict(list)        # bit -> instruction indices that write it
    used = defaultdict(list)        # bit -> instruction indices conditioned on it
    blocks = []                     # (context tuple, [indices])
    cur_ctx, cur = None, []
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        if op == 'PUSH_CONDITION':
            stack.append(cond)
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            continue
        ctx = tuple(stack) + ((cond,) if cond is not None else ())
        if op in ('HMR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1'):
            for bb in b:
                made[bb].append(i)
        for bb in ctx:
            used[bb].append(i)
        if ctx:
            if ctx != cur_ctx:
                if cur:
                    blocks.append((cur_ctx, cur))
                cur_ctx, cur = ctx, []
            cur.append(i)
        else:
            if cur:
                blocks.append((cur_ctx, cur))
            cur_ctx, cur = None, []
    if cur:
        blocks.append((cur_ctx, cur))
    print('classical bits written', len(made), ' bits used as conditions', len(used))
    kinds = Counter()
    for ctx, idx in blocks:
        ops = tuple(prog[i][1] for i in idx)
        tl = sum(1 for o in ops if o in TOFFOLI_LIKE)
        kinds[(len(ctx), tl, ' '.join(sorted(set(ops))))] += 1
    print('blocks', len(blocks))
    for (depth, tl, ops), n in sorted(kinds.items(), key=lambda kv: -kv[1])[:30]:
        print(f'  {n:4d} x depth {depth} toffoli-like {tl}: {ops}')
    tot = Counter()
    for ctx, idx in blocks:
        for i in idx:
            if prog[i][1] in TOFFOLI_LIKE:
                tot[(prog[i][1], len(ctx))] += 1
    print('conditioned toffoli-like by (op, depth):', dict(tot))
    shown = 0
    for ctx, idx in blocks:
        if any(prog[i][1] in TOFFOLI_LIKE for i in idx) and shown < a.show:
            shown += 1
            print('--- block ctx', ctx, 'writers', [made[bb][:3] for bb in ctx])
            for i in idx[:14]:
                num, op, q, b, ang, cond = prog[i]
                print(f'    [{i}] {op} q{q} b{b}' + (f' if b{cond}' if cond is not None else ''))
    # how far a condition bit is used after it is made
    gaps = []
    for bb, uses in used.items():
        if made.get(bb):
            gaps.append(uses[-1] - made[bb][0])
    if gaps:
        gaps.sort()
        print('bit lifetime (instructions from first write to last use): median', gaps[len(gaps) // 2], 'max', gaps[-1])


if __name__ == '__main__':
    main()
