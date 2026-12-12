"""Segment the Toffolis recorded by lintrack into bilinear blocks and classify them.

usage: python ltblocks.py LINTRACK.bin [MAXDIM]

A block is a maximal run of consecutive Toffolis whose control forms do not depend on products made inside the run.
Within a block, each Toffoli's two control forms are assigned to a left span X and a right span Y (the assignment
that grows the spans least).  A run also ends when either span would exceed MAXDIM (default 480).
Prints a histogram of (Toffolis, dim X, dim Y) and the first ops of each block type.
"""
import sys
from collections import Counter, defaultdict
import numpy as np


def load(path):
    raw = open(path, 'rb').read()
    magic, nq, nvars, W, ntof = np.frombuffer(raw[:20], dtype=np.uint32)
    assert magic == 0x4c494e54
    rec = 20 + 16 * W
    recs = []
    for t in range(ntof):
        off = 20 + t * rec
        op, code, a, b, c = np.frombuffer(raw[off:off + 20], dtype=np.uint32)
        fa = int.from_bytes(raw[off + 20:off + 20 + 8 * W], 'little')
        fb = int.from_bytes(raw[off + 20 + 8 * W:off + 20 + 16 * W], 'little')
        recs.append((int(op), int(code), int(a), int(b), int(c), fa, fb))
    return int(nq), int(nvars), recs


class Span:
    def __init__(self):
        self.piv = {}  # pivot bit -> vector

    def reduce(self, v):
        while v:
            p = v.bit_length() - 1
            if p not in self.piv:
                return v
            v ^= self.piv[p]
        return 0

    def add(self, v):
        v = self.reduce(v)
        if v:
            self.piv[v.bit_length() - 1] = v
            return 1
        return 0

    def dim(self):
        return len(self.piv)


def segment(nq, recs, maxdim=480):
    blocks = []
    cur = None
    for t, (op, code, a, b, c, fa, fb) in enumerate(recs):
        pmask_lo = nq + 1  # product variables start here
        if cur is not None:
            dep = ((fa | fb) >> (pmask_lo + cur['t0'])) != 0  # depends on a product made in this block
            if not dep:
                X, Y = cur['X'], cur['Y']
                ca = (X.reduce(fa) != 0) + (Y.reduce(fb) != 0)
                cb = (X.reduce(fb) != 0) + (Y.reduce(fa) != 0)
                l, r = (fa, fb) if ca <= cb else (fb, fa)
                if X.dim() + (X.reduce(l) != 0) <= maxdim and Y.dim() + (Y.reduce(r) != 0) <= maxdim:
                    X.add(l); Y.add(r); cur['n'] += 1
                    continue
            blocks.append(cur)
        cur = {'t0': t, 'op0': op, 'n': 1, 'X': Span(), 'Y': Span()}
        cur['X'].add(fa); cur['Y'].add(fb)
    if cur is not None:
        blocks.append(cur)
    return blocks


def main():
    nq, nvars, recs = load(sys.argv[1])
    maxdim = int(sys.argv[2]) if len(sys.argv) > 2 else 480
    blocks = segment(nq, recs, maxdim)
    kinds = Counter()
    first = defaultdict(list)
    for b in blocks:
        dx, dy = sorted((b['X'].dim(), b['Y'].dim()))
        key = (b['n'], dx, dy)
        kinds[key] += 1
        if len(first[key]) < 3:
            first[key].append(b['op0'])
    total = sum(b['n'] for b in blocks)
    print(f'{len(recs)} Toffolis in {len(blocks)} blocks')
    print('   T  dimX dimY  count  T-share  first ops')
    for key, cnt in sorted(kinds.items(), key=lambda kv: -kv[0][0] * kv[1])[:40]:
        n, dx, dy = key
        print(f'{n:5d} {dx:4d} {dy:4d} {cnt:6d} {100 * n * cnt / total:6.2f}%  {first[key]}')


if __name__ == '__main__':
    main()
