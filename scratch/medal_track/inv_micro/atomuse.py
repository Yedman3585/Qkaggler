"""Uses of every Toffoli product (fork INVSQRT, 25.12): is it ever a control of a nonlinear gate, or only phased?

Symbolic pass: wires hold affine forms over atoms (frozensets; atom 0 = constant 1).  Each top-level unconditional
CCX creates an atom.  For every atom count: nonlinear uses (control of CCX/CSWAP, or swapped by CSWAP), phase
uses by kind (Z, S/S+, T, rotation, CZ, CCZ) and HMRs of a wire containing it.  An atom with no nonlinear use
exists only for phases; if its phases are S-type on the bare product, a controlled-S (3 T = 0.75) could replace
the Toffoli (1).

    python atomuse.py circuit.kmx
"""
import sys
from collections import Counter, defaultdict
from kmxops import parse

ops, regs = parse(sys.argv[1])
x_wires = [int(l.split()[1][1:]) for l in regs if l.split()[2] == 'r0']
counter = [1]


def new_atom():
    b = counter[0]
    counter[0] += 1
    return b


form = {q: frozenset() for q in range(64)}
for q in x_wires:
    form[q] = frozenset([new_atom()])
origin = {}                 # atom -> op index of its CCX
uses = defaultdict(Counter)
stack = []


def note(w, kind):
    for a in form[w]:
        if a in origin:
            uses[a][kind] += 1


for o in ops:
    i, n, q = o['i'], o['name'], o['q']
    if n == 'PUSH_CONDITION':
        stack.append(dict(form))
        continue
    if n == 'POP_CONDITION':
        saved = stack.pop()
        for w in list(form):
            if form[w] != saved[w]:
                form[w] = frozenset([new_atom()])
        continue
    cond = o['cond'] is not None or bool(stack)
    if n == 'Z':
        note(q[0], 'Z' + ('c' if cond else ''))
    elif n == 'Z_POW':
        a = o['ang']
        k = 'S' if a in ('0.5', '1.5') else 'T' if a in ('0.25', '1.75') else 'rot'
        note(q[0], k + ('c' if cond else ''))
    elif n == 'CZ':
        note(q[0], 'CZ' + ('c' if cond else '')); note(q[1], 'CZ' + ('c' if cond else ''))
    elif n == 'CCZ':
        for w in q:
            note(w, 'CCZ' + ('c' if cond else ''))
    elif n == 'HMR':
        note(q[0], 'HMR' + ('c' if cond else ''))
    elif n == 'CCX':
        note(q[0], 'ctl'); note(q[1], 'ctl')
    elif n == 'CSWAP':
        note(q[0], 'ctl'); note(q[1], 'swp'); note(q[2], 'swp')
    # writes
    if n == 'X':
        form[q[0]] = frozenset([new_atom()]) if o['cond'] is not None else form[q[0]] ^ frozenset([0])
    elif n == 'CX':
        form[q[1]] = frozenset([new_atom()]) if o['cond'] is not None else form[q[1]] ^ form[q[0]]
    elif n == 'CCX':
        if o['cond'] is None and not stack:
            a = new_atom()
            origin[a] = i
            form[q[2]] = form[q[2]] ^ frozenset([a])
        else:
            form[q[2]] = frozenset([new_atom()])
    elif n == 'SWAP':
        if o['cond'] is not None:
            form[q[0]] = frozenset([new_atom()]); form[q[1]] = frozenset([new_atom()])
        else:
            form[q[0]], form[q[1]] = form[q[1]], form[q[0]]
    elif n == 'CSWAP':
        form[q[1]] = frozenset([new_atom()]); form[q[2]] = frozenset([new_atom()])
    elif n in ('HMR', 'R'):
        form[q[0]] = frozenset()

nonl = [a for a in origin if uses[a]['ctl'] or uses[a]['swp']]
phase_only = [a for a in origin if not (uses[a]['ctl'] or uses[a]['swp'])]
print('atoms from top-level CCX', len(origin), 'with a nonlinear use', len(nonl), 'phase/measure only', len(phase_only))
sig = Counter()
for a in phase_only:
    sig[tuple(sorted(k for k in uses[a] if uses[a][k]))] += 1
for k, v in sig.most_common(30):
    print(v, k)
print()
for a in phase_only:
    u = uses[a]
    if any(k.startswith('S') or k.startswith('T') for k in u):
        print('atom from op', origin[a], ops[origin[a]]['line'], dict(u))
for a in phase_only:
    if not uses[a]:
        k = origin[a]
        print('UNUSED atom from op', k, ops[k]['line'])
        for j in range(k - 8, k + 30):
            print('   ', j, ops[j]['line'])
