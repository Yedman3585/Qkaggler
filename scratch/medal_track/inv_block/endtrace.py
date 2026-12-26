"""Trace the end segment of an invsqrt circuit: for every non-CX op in [START, END) print the operand wires as
functions of k restricted to the current branch (scratch, 25.12, fork INVSQRT BLOCK).

usage: endtrace.py circuit.kmx START [END] [--all]
Classes: c1 = k in {0,1}, c2..c10 = k.  A wire value is printed as the set of classes where it is 1, or 'x?' if it
is not a function of k on the current branch.  x wires are printed by name.
"""
import sys
import numpy as np

sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/tools')
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_block')
from analyze_invsqrt import SPEC, table, column  # noqa: E402
from endflags import load, kclass  # noqa: E402


def kfun(v, mask, kx, size):
    on = column(v & mask, size)
    m = column(mask, size)
    out = []
    for k in range(11):
        sel = (kx == k) & m
        if not sel.any():
            continue
        fr = on[sel].mean()
        if fr not in (0.0, 1.0):
            return None
        if fr == 1.0:
            out.append(k)
    return out


def fmt(v, mask, kx, size, q, x_ids):
    if q in x_ids:
        return 'x%d' % x_ids.index(q)
    f = kfun(v, mask, kx, size)
    if f is None:
        return 'q%d=x?' % q
    return 'q%d={%s}' % (q, ','.join(map(str, f)))


def main():
    path, start = sys.argv[1], int(sys.argv[2])
    end = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('-') else None
    show_all = '--all' in sys.argv
    prog, x_ids, nq = load(path)
    xs = np.arange(1, SPEC.max_x + 1, dtype=np.uint64)
    kx = kclass(xs)
    size = len(xs)
    ones = (1 << size) - 1
    rng = np.random.default_rng(1)
    state = [0] * nq
    for k, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(k)) & np.uint64(1))
    bits = {}
    stack = [ones]
    end = end or len(prog)
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        mask = stack[-1] if cond is None else stack[-1] & bits.get(cond, 0)
        tr = start <= i < end
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            if tr:
                print('%d PUSH b%d  depth %d  w=%.4f' % (i, cond, len(stack) - 1, mask.bit_count() / size))
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            if tr:
                print('%d POP' % i)
            continue
        if tr and (show_all or op not in ('CX', 'X')):
            w = mask.bit_count() / size
            desc = ' '.join(fmt(state[a], mask, kx, size, a, x_ids) for a in q)
            extra = ''
            if op in ('HMR',):
                alive = [a for a in range(nq) if a not in x_ids and a != q[0] and state[a] & mask]
                extra = '  alive: ' + ' '.join(fmt(state[a], mask, kx, size, a, x_ids) for a in alive)
            print('%d %s %s%s  w=%.4f%s' % (i, op, desc, (' b%d' % b[0]) if b else '', w, extra))
        if op == 'CX':
            state[q[1]] ^= state[q[0]] & mask
        elif op == 'CCX':
            state[q[2]] ^= state[q[0]] & state[q[1]] & mask
        elif op == 'X':
            state[q[0]] ^= mask
        elif op in ('SWAP', 'CSWAP'):
            a, c = q[-2], q[-1]
            delta = (state[a] ^ state[c]) & mask
            if op == 'CSWAP':
                delta &= state[q[0]]
            state[a] ^= delta
            state[c] ^= delta
        elif op in ('HMR', 'R'):
            outcome = int.from_bytes(rng.bytes((size + 7) // 8), 'little') & ones
            if op == 'HMR':
                bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (outcome & mask)
            state[q[0]] &= ones ^ mask
        elif op == 'BIT_INVERT':
            bits[b[0]] = bits.get(b[0], 0) ^ mask
            if tr:
                print('%d BIT_INVERT b%d' % (i, b[0]))
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        if i + 1 >= end:
            break


if __name__ == '__main__':
    main()
