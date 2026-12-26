"""Screen: linearly dependent products inside a burst of Toffolis (fork INVSQRT, 25.12).

Symbolic pass as in samemerge.py: wires hold affine forms over atoms (input bits, CCX results, anything changed
by conditional code).  A burst = top-level unconditional CCX separated only by linear gates (CX, X, SWAP), at most
GAP ops apart.  Each product L*M is a quadratic polynomial over atoms; if some subset of a burst's products sums to
an affine form, one Toffoli of the subset is redundant (compute it last as that XOR of the others, if their wires
still hold them) — the 'live' screen only sees the case where the redundant product comes last.

    python clusterdep.py circuit.kmx [--gap 40]
"""
import sys
from kmxops import parse

GAP = 40
if '--gap' in sys.argv:
    GAP = int(sys.argv[sys.argv.index('--gap') + 1])
ops, regs = parse(sys.argv[1])
x_wires = [int(l.split()[1][1:]) for l in regs if l.split()[2] == 'r0']

counter = [1]


def new_atom():
    b = counter[0]
    counter[0] += 1
    return b


form = {q: frozenset() for q in range(64)}     # affine form: frozenset of atom ids, atom 0 = constant 1
for q in x_wires:
    form[q] = frozenset([new_atom()])


def xor(a, b):
    return a ^ b


def product(L, M):
    """quadratic polynomial as frozenset of monomials (sorted tuples); constants/linear kept as 1-tuples/()"""
    out = set()
    for a in L:
        for b in M:
            if a == 0 and b == 0:
                m = ()
            elif a == 0:
                m = (b,)
            elif b == 0:
                m = (a,)
            elif a == b:
                m = (a,)
            else:
                m = (min(a, b), max(a, b))
            out ^= {m}
    return frozenset(out)


bursts = []
cur = []
stack = []
info = {}
last_nonlin = -10 ** 9
for o in ops:
    i, n, q = o['i'], o['name'], o['q']
    if n == 'PUSH_CONDITION':
        stack.append(dict(form))
        if cur:
            bursts.append(cur); cur = []
        continue
    if n == 'POP_CONDITION':
        saved = stack.pop()
        for w in list(form):
            if form[w] != saved[w]:
                form[w] = frozenset([new_atom()])
        continue
    cond = o['cond'] is not None
    top = not stack
    linear = n in ('CX', 'X', 'SWAP') and not cond
    if n == 'CCX' and top and not cond:
        L, M = form[q[0]], form[q[1]]
        a = new_atom()
        info[i] = (q[2], product(L, M), a)
        if cur and i - cur[-1] <= GAP:
            cur.append(i)
        else:
            if len(cur) >= 2:
                bursts.append(cur)
            cur = [i]
        form[q[2]] = form[q[2]] ^ frozenset([a])
        continue
    if not linear and n not in ('Z', 'CZ', 'Z_POW', 'CCZ', 'NEG'):
        if len(cur) >= 2:
            bursts.append(cur)
        cur = []
    if n == 'X':
        form[q[0]] = frozenset([new_atom()]) if cond else form[q[0]] ^ frozenset([0])
    elif n == 'CX':
        form[q[1]] = frozenset([new_atom()]) if cond else form[q[1]] ^ form[q[0]]
    elif n == 'CCX':
        form[q[2]] = frozenset([new_atom()])
    elif n == 'SWAP':
        if cond:
            form[q[0]] = frozenset([new_atom()]); form[q[1]] = frozenset([new_atom()])
        else:
            form[q[0]], form[q[1]] = form[q[1]], form[q[0]]
    elif n == 'CSWAP':
        form[q[1]] = frozenset([new_atom()]); form[q[2]] = frozenset([new_atom()])
    elif n in ('HMR', 'R'):
        form[q[0]] = frozenset()
if len(cur) >= 2:
    bursts.append(cur)

hits = 0
for b in bursts:
    # quadratic parts only (monomials of length 2)
    vecs = []
    for k in b:
        quad = frozenset(m for m in info[k][1] if len(m) == 2)
        vecs.append((quad, 1 << len(vecs)))
    rows = {}
    deps = []
    for v, prov in vecs:
        v = set(v)
        while v:
            top = max(v)
            if top in rows:
                rv, rp = rows[top]
                v ^= rv
                prov ^= rp
            else:
                rows[top] = (set(v), prov)
                break
        if not v:
            deps.append(prov)
    if deps:
        hits += 1
        print('burst', b[0], '-', b[-1], 'n', len(b), 'dependencies:',
              [[b[j] for j in range(len(b)) if d >> j & 1] for d in deps])
print('bursts', len(bursts), 'with dependent products', hits, 'atoms', counter[0])
