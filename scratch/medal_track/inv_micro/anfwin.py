"""ANF of every wire after a window of ops (X, CX, CCX, SWAP only), in terms of the wire values at its start."""
import sys
from kmxops import parse


def anf_window(ops, lo, hi):
    val = {}
    def get(q):
        if q not in val:
            val[q] = {frozenset([q])}
        return val[q]
    for o in ops[lo:hi]:
        n, q = o['name'], o['q']
        if n == 'X':
            get(q[0]); val[q[0]] = val[q[0]] ^ {frozenset()}
        elif n == 'CX':
            val[q[1]] = get(q[1]) ^ get(q[0])
        elif n == 'CCX':
            a, b = get(q[0]), get(q[1])
            prod = set()
            for m1 in a:
                for m2 in b:
                    prod ^= {m1 | m2}
            val[q[2]] = get(q[2]) ^ prod
        elif n == 'SWAP':
            a, b = get(q[0]), get(q[1]); val[q[0]], val[q[1]] = b, a
        elif n in ('Z', 'CZ', 'Z_POW', 'CCZ'):
            pass
        else:
            raise SystemExit('op %s in window at %d' % (n, o['i']))
    return val


def fmt(p):
    terms = sorted(p, key=lambda m: (len(m), sorted(m)))
    return ' + '.join('1' if not m else '*'.join('q%d' % v for v in sorted(m)) for m in terms) or '0'


if __name__ == '__main__':
    ops, _ = parse(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    v = anf_window(ops, lo, hi)
    for q in sorted(v):
        if v[q] != {frozenset([q])}:
            print('q%d =' % q, fmt(v[q]))
