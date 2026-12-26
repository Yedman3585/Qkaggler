"""Screen: runs of Toffolis into the same target wire whose products add up to a lower-rank quadratic form
(fork INVSQRT, 25.12).

Symbolic pass over the kmx: every wire holds an affine form over atoms (input bits, and one new atom per nonlinear
result: CCX product, CSWAP outputs, anything changed inside a conditional block or by a conditional write).
For each top-level unconditional CCX the product L*M of its two control forms is recorded.  A run = consecutive
CCX into the same target with no read of the target in between (reads: control use, phase gates, HMR, SWAP).
The run adds sum_k L_k M_k to the target; its alternating bilinear part B = sum_k (l_k m_k^T + m_k l_k^T) has
rank 2r, so r Toffolis suffice (plus CX/X for the affine rest) if the factors are available on the wires at one
moment of the run.  Report runs with r < run length.

    python samemerge.py circuit.kmx [--maxrun 6]
"""
import sys
from kmxops import parse

ops, regs = parse(sys.argv[1])
x_wires = []
for line in regs:
    t = line.split()
    if t[2] == 'r0':
        x_wires.append(int(t[1][1:]))

natoms = [1]          # bit 0 = constant 1


def new_atom():
    b = natoms[0]
    natoms[0] += 1
    return 1 << b


form = {}
for q in range(64):
    form[q] = 0
for q in x_wires:
    form[q] = new_atom()

ccx_info = {}          # op index -> (target, L, M)
stack = []             # saved forms at PUSH
reads_since = {}       # target -> True if read since last CCX into it
last_ccx = {}          # target -> list of CCX indices in the current run


def end_run(t):
    last_ccx.pop(t, None)


runs = []
for o in ops:
    i, n, q = o['i'], o['name'], o['q']
    top = not stack
    if n == 'PUSH_CONDITION':
        stack.append(dict(form))
        continue
    if n == 'POP_CONDITION':
        saved = stack.pop()
        for w in list(form):
            if form[w] != saved[w]:
                form[w] = new_atom()
                end_run(w)
        continue
    cond = o['cond'] is not None
    # reads that end runs
    if n == 'CX':
        end_run(q[0])
    elif n == 'CCX':
        end_run(q[0]); end_run(q[1])
    elif n in ('Z', 'Z_POW', 'CZ', 'CCZ', 'CSWAP', 'SWAP', 'HMR', 'R'):
        for w in q:
            end_run(w)
    # writes
    if n == 'X':
        if cond:
            form[q[0]] = new_atom(); end_run(q[0])
        else:
            form[q[0]] ^= 1
    elif n == 'CX':
        if cond:
            form[q[1]] = new_atom(); end_run(q[1])
        else:
            form[q[1]] ^= form[q[0]]
    elif n == 'CCX':
        t = q[2]
        if cond or not top:
            form[t] = new_atom(); end_run(t)
        else:
            L, M = form[q[0]], form[q[1]]
            ccx_info[i] = (t, L, M)
            form[t] ^= new_atom()
            last_ccx.setdefault(t, []).append(i)
            if len(last_ccx[t]) >= 2:
                runs.append(list(last_ccx[t]))
    elif n == 'SWAP':
        if cond:
            form[q[0]] = new_atom(); form[q[1]] = new_atom()
        else:
            form[q[0]], form[q[1]] = form[q[1]], form[q[0]]
    elif n == 'CSWAP':
        form[q[1]] = new_atom(); form[q[2]] = new_atom()
    elif n in ('HMR', 'R'):
        form[q[0]] = 0


def alt_rank(pairs):
    """rank of sum (l m^T + m l^T) over GF(2), forms as ints (bit 0 constant ignored)."""
    # build the matrix rows indexed by atom: row_a = sum over pairs of (l_a * m + m_a * l)
    rows = {}
    for l, m in pairs:
        l &= ~1
        m &= ~1
        b = l
        while b:
            a = b & -b
            rows[a] = rows.get(a, 0) ^ m
            b ^= a
        b = m
        while b:
            a = b & -b
            rows[a] = rows.get(a, 0) ^ l
            b ^= a
    # remove diagonal (a*a = a is linear)
    vecs = []
    for a, r in rows.items():
        r &= ~a
        if r:
            vecs.append(r)
    piv = {}
    rank = 0
    for v in vecs:
        while v:
            top = v.bit_length() - 1
            if top in piv:
                v ^= piv[top]
            else:
                piv[top] = v
                rank += 1
                break
    return rank


seen = set()
hits = 0
for run in runs:
    key = tuple(run)
    if key in seen:
        continue
    seen.add(key)
    pairs = [(ccx_info[k][1], ccx_info[k][2]) for k in run]
    r = alt_rank(pairs)
    need = r // 2
    if need < len(run):
        hits += 1
        print('run', run, 'target q%d' % ccx_info[run[0]][0], 'len', len(run), 'alt rank', r, '-> need', need)
        for k in run:
            print('   ', k, ops[k]['line'])
print('runs', len(seen), 'reducible', hits, 'atoms', natoms[0])
