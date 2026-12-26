"""Parse an invsqrt kmx (text) into a list of ops with read/write sets (scratch, 25.12, fork INVSQRT).

op = dict(i, name, q (list of qubit ints), ang (str or None), cond (classical bit int or None), line (str), depth (PUSH depth))
"""
import re

TWO_Q = {'CX', 'CZ', 'SWAP'}
THREE_Q = {'CCX', 'CCZ', 'CSWAP'}


def parse(path):
    ops = []
    regs = []
    depth = 0
    stack = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('APPEND_TO_REGISTER') or line.startswith('REGISTER'):
            if line.startswith('APPEND_TO_REGISTER'):
                regs.append(line)
            continue
        toks = line.split()
        name = toks[0]
        cond = None
        if 'if' in toks:
            k = toks.index('if')
            cond = int(toks[k + 1][1:])
            toks = toks[:k]
        qs = [int(t[1:]) for t in toks[1:] if t.startswith('q')]
        bs = [int(t[1:]) for t in toks[1:] if t.startswith('b')]
        ang = None
        if name == 'Z_POW':
            ang = toks[2]
        op = dict(i=len(ops), name=name, q=qs, b=bs, ang=ang, cond=cond, line=line, depth=depth, conds=tuple(stack))
        if name == 'PUSH_CONDITION':
            stack.append(cond)
            depth += 1
        elif name == 'POP_CONDITION':
            stack.pop()
            depth -= 1
        ops.append(op)
    return ops, regs


def writes(op):
    n, q = op['name'], op['q']
    if n in ('X', 'R', 'HMR'):
        return [q[0]]
    if n == 'CX':
        return [q[1]]
    if n == 'CCX':
        return [q[2]]
    if n == 'SWAP':
        return [q[0], q[1]]
    if n == 'CSWAP':
        return [q[1], q[2]]
    return []


def reads(op):
    """qubits whose value influences something (controls, phase args, swap partners)."""
    n, q = op['name'], op['q']
    if n == 'CX':
        return [q[0]]
    if n == 'CCX':
        return [q[0], q[1]]
    if n in ('Z', 'Z_POW', 'CZ', 'CCZ'):
        return list(q)
    if n == 'CSWAP':
        return list(q)
    if n == 'SWAP':
        return list(q)
    if n == 'HMR':
        return [q[0]]
    return []
