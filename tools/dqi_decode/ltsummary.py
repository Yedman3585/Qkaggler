"""Aggregate lintrack block inventories over several windows.

usage: python ltsummary.py LABEL FILE1.bin [FILE2.bin ...]

Classifies each block (see ltblocks.segment) by its Toffoli count T:
  k42   T a multiple of 42 (GF(2^12) products, alone or as evaluation-based polynomial products)
  g99   T == 99 (GF(2^24) products)
  p70   T == 70 (one GF(2^12) element times two)
  small T <= 20
  other everything else
and prints the totals and the 25 most expensive (T, dimX, dimY) kinds.
"""
import sys
from collections import Counter
from ltblocks import load, segment

label, files = sys.argv[1], sys.argv[2:]
cat = Counter()
kinds = Counter()
total = 0
for f in files:
    nq, nvars, recs = load(f)
    for b in segment(nq, recs):
        n = b['n']
        dx, dy = sorted((b['X'].dim(), b['Y'].dim()))
        total += n
        kinds[(n, dx, dy)] += 1
        if n % 42 == 0:
            cat['k42'] += n
        elif n == 99:
            cat['g99'] += n
        elif n == 70:
            cat['p70'] += n
        elif n <= 20:
            cat['small'] += n
        else:
            cat['other'] += n
print(f'{label}: {total} Toffolis')
for k in ('k42', 'g99', 'p70', 'small', 'other'):
    print(f'  {k:6s} {cat[k]:7d}  {100 * cat[k] / max(total, 1):5.1f}%' + (f'  = {cat[k] // 42} K-products' if k == 'k42' else ''))
print('  top kinds by T (T, dimX, dimY): count')
for (n, dx, dy), c in sorted(kinds.items(), key=lambda kv: -kv[0][0] * kv[1])[:25]:
    print(f'    {n:5d} {dx:4d} {dy:4d}: {c}')
