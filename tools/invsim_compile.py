"""Compile an invsqrt kmx circuit into the binary op file read by tools/invsim.cpp.

Z_POW angles are converted exactly (from the decimal text) to units of 2^-64 turns, rounded like the verifier's
half_turns_to_units.  Each Z_POW is classified like verify_submission_invsqrt.z_pow_class: clifford (multiple of
1/2 half-turn), t (multiple of 1/4) or rotation.

    python tools/invsim_compile.py circuit.kmx circuit.iops

Format (little endian): u64 n_ops, u32 n_qubits, u32 n_bits, u32 width, then width u32 x-register qubits, then
n_ops records {u8 code, u8 cond, u8 zclass, u8 pad, u32 a, u32 b, u32 c, u32 cb, u64 angle_units}.
"""
from __future__ import annotations

import re
import struct
import sys
from fractions import Fraction

CODES = {'X': 0, 'CX': 1, 'CCX': 2, 'Z': 3, 'CZ': 4, 'CCZ': 5, 'SWAP': 6, 'CSWAP': 7, 'R': 8, 'HMR': 9,
         'BIT_INVERT': 10, 'BIT_STORE0': 11, 'BIT_STORE1': 12, 'NEG': 13, 'PUSH_CONDITION': 14,
         'POP_CONDITION': 15, 'Z_POW': 16}
MASK64 = (1 << 64) - 1


def units(half_turns: Fraction) -> int:
    n, d = half_turns.numerator, half_turns.denominator
    return (((n << 64) // d + 1) >> 1) & MASK64


def zclass(h: Fraction) -> int:
    if h % Fraction(1, 2) == 0:
        return 0
    if h % Fraction(1, 4) == 0:
        return 1
    return 2


def main():
    src, dst = sys.argv[1], sys.argv[2]
    regs, rq = {}, {}
    ops = []
    nq = nb = 0
    for line in open(src):
        tk = line.split()
        if not tk:
            continue
        if tk[0] == 'REGISTER':
            regs[int(tk[1][1:])] = re.search(r'"(.*)"', line).group(1)
            continue
        if tk[0] == 'APPEND_TO_REGISTER':
            rq.setdefault(int(tk[2][1:]), []).append(int(tk[1][1:]))
            nq = max(nq, int(tk[1][1:]) + 1)
            continue
        code = CODES[tk[0]]
        cond, cb = 0, 0
        if 'if' in tk:
            i = tk.index('if')
            cond, cb = 1, int(tk[i + 1][1:])
            nb = max(nb, cb + 1)
            tk = tk[:i]
        args, angle, zc = [], 0, 0
        for t in tk[1:]:
            if t[0] == 'q':
                args.append(int(t[1:])); nq = max(nq, args[-1] + 1)
            elif t[0] == 'b':
                args.append(int(t[1:])); nb = max(nb, args[-1] + 1)
            else:
                h = Fraction(t)
                angle, zc = units(h), zclass(h)
        args += [0] * (3 - len(args))
        ops.append(struct.pack('<BBBBIIIIQ', code, cond, zc, 0, args[0], args[1], args[2], cb, angle))
    xq = [rq[r] for r, nm in regs.items() if nm == 'x'][0]
    with open(dst, 'wb') as f:
        f.write(struct.pack('<QIII', len(ops), nq, nb, len(xq)))
        f.write(struct.pack(f'<{len(xq)}I', *xq))
        f.write(b''.join(ops))
    nz = sum(1 for o in ops if o[0] == 16)
    print(f'{len(ops)} ops, {nq} qubits, {nb} bits, x width {len(xq)}, {nz} Z_POW')


if __name__ == '__main__':
    main()
