"""Where are the classical bits written in an op window read later?

usage: python bituse.py OPSFILE LO HI [SCAN_END]

For every bit written in [LO, HI) (HMR result, BIT_STORE, BIT_INVERT target), report the first later op that reads
it (as a condition or as the source of a conditioned BIT_INVERT) before the bit is overwritten by HMR or BIT_STORE.
Ops after HI are scanned in chunks up to SCAN_END (default: end of file).
"""
import sys
import numpy as np
from opsfind import open_ops

HMR, BINV, BS0, BS1, PUSH = 9, 10, 11, 12, 14


def written_bits(o):
    code = o['code']
    w = set(o['b'][code == HMR].tolist())
    for c in (BINV, BS0, BS1):
        w |= set(o['a'][code == c].tolist())
    return w


def main():
    n, nq, ops = open_ops(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    end = int(sys.argv[4]) if len(sys.argv) > 4 else n
    w = ops[lo:hi]
    lastw = {}
    for kind, code, fld in (('HMR', HMR, 'b'), ('BINV', BINV, 'a'), ('BS0', BS0, 'a'), ('BS1', BS1, 'a')):
        idx = np.nonzero(w['code'] == code)[0]
        for i, bit in zip(idx.tolist(), w[fld][idx].tolist()):
            if bit not in lastw or lastw[bit][0] < i: lastw[bit] = (i, kind)
    live = set(lastw)
    print(f'{len(live)} bits written in [{lo},{hi}); last write kinds:',
          {k: sum(1 for v in lastw.values() if v[1] == k) for k in ('HMR', 'BINV', 'BS0', 'BS1')})
    first_read = {}
    pos = hi
    step = 1 << 22
    while live and pos < end:
        o = ops[pos:min(pos + step, end)]
        code = o['code']
        cond = o['cond'] != 0
        cb = o['cb']
        larr = np.fromiter(live, np.int64)
        # reads: any conditional op whose condition bit is live (PUSH included)
        rd = np.nonzero(cond & np.isin(cb, larr))[0]
        # overwrites: HMR result bit or BIT_STORE target (unconditional)
        ow_mask = ((code == HMR) & np.isin(o['b'], larr)) | (((code == BS0) | (code == BS1)) & ~cond & np.isin(o['a'], larr))
        ow = np.nonzero(ow_mask)[0]
        events = sorted([(int(i), 'r', int(cb[i])) for i in rd] +
                        [(int(i), 'w', int(o['b'][i]) if code[i] == HMR else int(o['a'][i])) for i in ow])
        for i, kind, bit in events:
            if bit not in live: continue
            if kind == 'r':
                first_read.setdefault(bit, pos + i)
            else:
                live.discard(bit)
        pos += step
    if not first_read:
        print('no later reads')
        return
    reads = np.array(sorted(first_read.values()))
    kinds = {}
    for b in first_read: kinds[lastw[b][1]] = kinds.get(lastw[b][1], 0) + 1
    print(f'{len(first_read)} bits read later (last write in window: {kinds}); first reads at ops:')
    edges = np.unique(np.concatenate([[hi], reads]))
    hist = {}
    for r in reads:
        k = int(r // 100000 * 100000)
        hist[k] = hist.get(k, 0) + 1
    for k in sorted(hist):
        print(f'  {k:>10d}  {hist[k]}')


if __name__ == '__main__':
    main()
