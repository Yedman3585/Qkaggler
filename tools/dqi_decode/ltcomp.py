"""Split lintrack blocks into connected components and histogram them.

usage: python ltcomp.py LABEL FILE1.bin [FILE2.bin ...]

Within each block (ltblocks.segment), two Toffolis are joined when their control forms share a variable (a window
qubit, the constant, or an earlier product).  Each component is then classified by (T, dimX, dimY), where X and Y are
the spans of the two sides chosen as in ltblocks.  Prints the kinds sorted by total T, with the first op of the
first instances.
"""
import sys
from collections import Counter, defaultdict
from ltblocks import load, segment, Span


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def bits(v):
    out = []
    while v:
        low = v & -v
        out.append(low.bit_length() - 1)
        v ^= low
    return out


def components(nq, recs, blk):
    """Return a list of lists of record indices, one per component of the block."""
    t0, n = blk['t0'], blk['n']
    idx = list(range(t0, t0 + n))
    parent = list(range(n))
    owner = {}
    for k, t in enumerate(idx):
        fa, fb = recs[t][5], recs[t][6]
        for v in bits((fa | fb) & ~(1 << nq)):  # the constant does not join components
            if v in owner:
                ra, rb = find(parent, owner[v]), find(parent, k)
                if ra != rb:
                    parent[ra] = rb
            else:
                owner[v] = k
    groups = defaultdict(list)
    for k, t in enumerate(idx):
        groups[find(parent, k)].append(t)
    return list(groups.values())


def spans(recs, ts):
    X, Y = Span(), Span()
    for t in ts:
        fa, fb = recs[t][5], recs[t][6]
        ca = (X.reduce(fa) != 0) + (Y.reduce(fb) != 0)
        cb = (X.reduce(fb) != 0) + (Y.reduce(fa) != 0)
        l, r = (fa, fb) if ca <= cb else (fb, fa)
        X.add(l)
        Y.add(r)
    return tuple(sorted((X.dim(), Y.dim())))


def main():
    label, files = sys.argv[1], sys.argv[2:]
    kinds = Counter()
    first = defaultdict(list)
    total = 0
    for f in files:
        nq, nvars, recs = load(f)
        for blk in segment(nq, recs):
            for ts in components(nq, recs, blk):
                dx, dy = spans(recs, ts)
                key = (len(ts), dx, dy)
                kinds[key] += 1
                total += len(ts)
                if len(first[key]) < 2:
                    first[key].append(recs[ts[0]][0])
    print(f'{label}: {total} Toffolis, {sum(kinds.values())} components')
    print('     T  dimX dimY  count  T-share  first ops')
    import os
    top = int(os.environ.get('LTCOMP_TOP', '45'))
    for key, cnt in sorted(kinds.items(), key=lambda kv: -kv[0][0] * kv[1])[:top]:
        n, dx, dy = key
        print(f'  {n:5d} {dx:4d} {dy:4d} {cnt:6d} {100 * n * cnt / total:6.2f}%  {first[key]}')


if __name__ == '__main__':
    main()
