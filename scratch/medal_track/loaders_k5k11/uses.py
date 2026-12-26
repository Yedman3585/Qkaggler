"""How many later Toffolis carry each high cache (as an XOR atom) in a control: a local drop of one cache must
repair every such use.
    python uses.py K.kmx
"""
import sys
from collections import Counter
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sched import parse

regs, ops = parse(sys.argv[1])
sel = regs['selection']
wr = [regs[n] for n in sorted((n for n in regs if n.startswith('word_')), key=lambda s: int(s[5:]))]
nq = max(1 + max(max(q) for _, q in ops if q), 46)
mask = [0] * nq          # Toffoli atoms per wire (bitmask)
lowsel = set(sel[:3])
hi_atoms = [0] * nq      # helper: does wire contain only high stuff? track via atoms of low selection bits
lowbits = [0] * nq
for i, q in enumerate(sel):
    lowbits[q] = 1 if i < 3 else 0
wordbits = [0] * nq
for reg in wr:
    for b, q in enumerate(reg):
        wordbits[q] = 1
kind = {}
uses = Counter()
uses_prod = Counter()
t = 0
for op, q in ops:
    if op == 'CX':
        mask[q[1]] ^= mask[q[0]]
        lowbits[q[1]] ^= lowbits[q[0]]
        wordbits[q[1]] ^= wordbits[q[0]]
    elif op == 'SWAP':
        for arr in (mask, lowbits, wordbits):
            arr[q[0]], arr[q[1]] = arr[q[1]], arr[q[0]]
    elif op in ('HMR', 'R'):
        mask[q[0]] = 0
        lowbits[q[0]] = 0
        wordbits[q[0]] = 0
    elif op == 'CCX':
        m = mask[q[0]] | mask[q[1]]
        isprod = any(kind.get(i) == 'P' for i in range(t) if (m >> i) & 1) or lowbits[q[0]] or lowbits[q[1]] \
            or wordbits[q[0]] or wordbits[q[1]]
        kind[t] = 'P' if isprod else 'H'
        for i in range(t):
            if (mask[q[0]] >> i) & 1 or (mask[q[1]] >> i) & 1:
                uses[i] += 1
                if kind[t] == 'P':
                    uses_prod[i] += 1
        mask[q[2]] ^= 1 << t
        t += 1
caches = [i for i in range(t) if kind[i] == 'H']
u = sorted(uses[i] for i in caches)
print(f'{sys.argv[1]}: {len(caches)} cache-like Toffolis; uses per cache in later Toffoli controls: '
      f'min {u[0]}, median {u[len(u)//2]}, max {u[-1]}; caches with <= 3 uses: {sum(1 for x in u if x <= 3)}')
print('  fewest-use caches (index: uses, of which products):', sorted(((uses[i], uses_prod[i], i) for i in caches))[:8])
