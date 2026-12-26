"""Evolution of the k-dependent wires through an invsqrt circuit (scratch, 25.12, fork INVSQRT BLOCK).

usage: kscan.py circuit.kmx STEP [FROM] [TO]
At every STEP-th op (and at every op where the set of k-function wires changes, if --fine) prints the non-x wires
that are nonzero, as k-sets if they are functions of k ('x?' otherwise).  Uses a stratified sample of x.
"""
import sys
import numpy as np

sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/tools')
sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/inv_block')
from analyze_invsqrt import SPEC, table, column  # noqa: E402
from endflags import load, kclass  # noqa: E402


def main():
    path, step = sys.argv[1], int(sys.argv[2])
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    prog, x_ids, nq = load(path)
    rng = np.random.default_rng(5)
    parts = [np.arange(1, 64)]
    for k in range(2, 11):
        a, b = 4 ** k, min(4 ** (k + 1) - 1, SPEC.max_x)
        parts.append(rng.integers(a, b + 1, 3000))
    xs = np.unique(np.concatenate(parts)).astype(np.uint64)
    kx = kclass(xs)
    size = len(xs)
    ones = (1 << size) - 1
    state = [0] * nq
    for k, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(k)) & np.uint64(1))
    xwant = {q: state[q] for q in x_ids}
    bits = {}
    stack = [ones]
    prev = None
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        if lo <= i <= hi and (i % step == 0 or i == hi):
            desc = []
            for w in range(nq):
                v = state[w]
                if w in x_ids:
                    if v != xwant[w]:
                        desc.append('x%d*' % x_ids.index(w))
                    continue
                if not v:
                    continue
                on = column(v, size)
                ks = []
                pure = True
                for k in range(11):
                    sel = kx == k
                    fr = on[sel].mean()
                    if fr == 1.0:
                        ks.append(k)
                    elif fr != 0.0:
                        pure = False
                        break
                desc.append('q%d=%s' % (w, ('{' + ','.join(map(str, ks)) + '}') if pure else 'x?'))
            line = ' '.join(desc)
            if line != prev:
                print('%d: %s' % (i, line))
                prev = line
        mask = stack[-1] if cond is None else stack[-1] & bits.get(cond, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            continue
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
        elif op in ('BIT_STORE0', 'BIT_STORE1'):
            bits[b[0]] = (bits.get(b[0], 0) & ~mask) | (mask if op == 'BIT_STORE1' else 0)
        if i > hi:
            break


if __name__ == '__main__':
    main()
