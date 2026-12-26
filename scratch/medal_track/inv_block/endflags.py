"""k-code flags at the end of an invsqrt circuit (scratch, 25.12, fork INVSQRT BLOCK).

usage: endflags.py circuit.kmx START [END]
  Runs the circuit bit-parallel on every x (no phases), snapshots the state before op START (0-based index into the
  op list without APPEND/REGISTER lines), prints every non-x wire that is nonzero there as a function of k (or says it
  is not a function of k), and the executed Toffoli-like weight of ops [START, END).
"""
import sys
import numpy as np

sys.path.insert(0, '/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/tools')
from analyze_invsqrt import SPEC, parse, table, column  # noqa: E402

TOFF = {'CCX', 'CCZ', 'CSWAP'}


def load(path):
    text = open(path).read()
    prog = parse(text)
    x_ids = []
    for line in text.splitlines():
        if line.startswith('APPEND_TO_REGISTER'):
            p = line.split()
            if p[2] == 'r0':
                x_ids.append(int(p[1][1:]))
    nq = 1 + max(max(q) for (_, _, q, _, _, _) in prog if q)
    return prog, x_ids, max(nq, 36)


def run(prog, x_ids, nq, xs, snap_at=(), weight_range=None, seed=1):
    size = len(xs)
    ones = (1 << size) - 1
    rng = np.random.default_rng(seed)
    state = [0] * nq
    for k, q in enumerate(x_ids):
        state[q] = table((xs >> np.uint64(k)) & np.uint64(1))
    bits = {}
    stack = [ones]
    snaps = {}
    wsum = 0.0
    wops = []
    for i, (num, op, q, b, ang, cond) in enumerate(prog):
        if i in snap_at:
            snaps[i] = (list(state), dict(bits), list(stack))
        mask = stack[-1] if cond is None else stack[-1] & bits.get(cond, 0)
        if op == 'PUSH_CONDITION':
            stack.append(mask)
            continue
        if op == 'POP_CONDITION':
            stack.pop()
            continue
        if weight_range and weight_range[0] <= i < weight_range[1] and op in TOFF:
            w = mask.bit_count() / size
            wsum += w
            wops.append((i, op, q, w))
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
    snaps['end'] = (list(state), dict(bits), list(stack))
    return snaps, wsum, wops


def kclass(xs):
    bl = np.array([int(x).bit_length() for x in xs])
    return (bl - 1) // 2


def describe(v, kx, size):
    on = column(v, size)
    out = []
    pure = True
    for k in range(11):
        sel = kx == k
        if not sel.any():
            continue
        fr = on[sel].mean()
        if fr in (0.0, 1.0):
            out.append(str(int(fr)))
        else:
            pure = False
            out.append('%.3f' % fr)
    return pure, out


def main():
    path, start = sys.argv[1], int(sys.argv[2])
    end = int(sys.argv[3]) if len(sys.argv) > 3 else None
    prog, x_ids, nq = load(path)
    xs = np.arange(1, SPEC.max_x + 1, dtype=np.uint64)
    kx = kclass(xs)
    snaps, wsum, wops = run(prog, x_ids, nq, xs, snap_at={start}, weight_range=(start, end or len(prog)))
    state = snaps[start][0]
    size = len(xs)
    print('ops', len(prog), 'x wires', x_ids, 'nq', nq)
    print('snapshot before op', start, prog[start][1:4])
    for q in range(nq):
        if q in x_ids:
            want = table((xs >> np.uint64(x_ids.index(q))) & np.uint64(1))
            if state[q] != want:
                print('x wire q%d differs from x' % q)
            continue
        if state[q]:
            pure, d = describe(state[q], kx, size)
            print('q%-2d %s %s' % (q, 'k-func' if pure else 'NOT k-func', ' '.join(d)))
    print('executed Toffoli-like weight in [%d, %s): %.6f over %d ops' % (start, end, wsum, len(wops)))
    for i, op, q, w in wops:
        print('  op %d %s %s w=%.4f' % (i, op, q, w))
    st = snaps['end'][0]
    for q in range(nq):
        if q in x_ids:
            continue
        if st[q]:
            print('END dirty q%d' % q)


if __name__ == '__main__':
    main()
