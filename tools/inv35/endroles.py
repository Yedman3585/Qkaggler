"""Match wires at END snapshots against rotation bits (from invsim --dump) on k=0 and k=1 inputs, and k bits."""
import sys, numpy as np
dump, snaps = sys.argv[1], sys.argv[2]
with open(dump, 'rb') as f:
    mx = int(np.frombuffer(f.read(8), np.uint64)[0]); nr = int(np.frombuffer(f.read(4), np.uint32)[0]); nwx = (mx + 63) // 64
    rb = np.frombuffer(f.read(8 * nr * nwx), np.uint64).reshape(nr, nwx)
R = np.stack([np.unpackbits(rb[r].view(np.uint8), bitorder='little')[:mx].astype(bool) for r in range(nr)])
x = np.arange(1, mx + 1); n = x.copy(); k = np.zeros(mx, int)
while (n < (1 << 20)).any():
    m = n < (1 << 20); n[m] <<= 2; k[m] += 1
d = np.load(snaps); S = d['snaps']; ops = list(d['ops']); nq = S.shape[1]
for si, op in enumerate(ops):
    B = np.stack([np.unpackbits(S[si, q].view(np.uint8), bitorder='little')[:mx].astype(bool) for q in range(nq)])
    live = [q for q in range(nq) if B[q].any()]
    row = []
    for q in live:
        tags = []
        for kk in (0, 1, 2, 3):
            sel = k == kk
            for r in range(nr):
                if (B[q][sel] == R[r][sel]).all(): tags.append(f'r{r}@k{kk}')
                elif (B[q][sel] != R[r][sel]).all(): tags.append(f'~r{r}@k{kk}')
        for j in range(4):
            kb = ((k >> j) & 1).astype(bool)
            if (B[q] == kb).all(): tags.append(f'k{j}')
        row.append(f'q{q}:' + (','.join(tags[:3]) if tags else '#'))
    print(f'op {op}: live {len(live)}\n   ' + '  '.join(row))
