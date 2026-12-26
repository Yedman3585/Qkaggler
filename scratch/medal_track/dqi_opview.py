"""Print ops of a dqisim ops file around given positions, and group never-firing Toffolis (read-only).

    python dqi_opview.py circuit.ops stats.bin [--ctx 6] [--max 8]
"""
import argparse
import numpy as np

NAMES = ['X', 'CX', 'CCX', 'Z', 'CZ', 'CCZ', 'SWAP', 'CSWAP', 'R', 'HMR', 'BINV', 'BS0', 'BS1', 'NEG', 'PUSH', 'POP']
ap = argparse.ArgumentParser()
ap.add_argument('ops')
ap.add_argument('stats')
ap.add_argument('--ctx', type=int, default=6)
ap.add_argument('--max', type=int, default=8)
a = ap.parse_args()
with open(a.ops, 'rb') as f:
    n = int(np.frombuffer(f.read(8), '<u8')[0])
    nq, nb, ns, ne = np.frombuffer(f.read(16), '<u4')
    off = 24
    for _ in range(ns + ne):
        k = int(np.frombuffer(f.read(4), '<u4')[0])
        f.read(4 * k)
        off += 4 + 4 * k
dt = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', '<u2'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4')])
ops = np.memmap(a.ops, dtype=dt, mode='r', offset=off, shape=(n,))
code = np.asarray(ops['code'])
tof_idx = np.flatnonzero((code == 2) | (code == 5) | (code == 7))
st = np.fromfile(a.stats, dtype='<u8')
ntof, shots = int(st[0]), int(st[1])
S = st[2:].reshape(ntof, 6)
dead = (S[:, 0] > 0) & (S[:, 3 if True else 4] == 0)
kind = code[tof_idx]
dead_ccx = dead & (kind == 2)
dead_ccz = (S[:, 0] > 0) & (kind == 5) & (S[:, 4] == 0)
idx = np.flatnonzero(dead_ccx | dead_ccz)
print(f'never-firing Toffolis: {len(idx)} (CCX {dead_ccx.sum()}, CCZ {dead_ccz.sum()}) of {ntof}; shots {shots}')
pos = tof_idx[idx]
# cluster by gaps
clusters = []
start = 0
for i in range(1, len(pos) + 1):
    if i == len(pos) or pos[i] - pos[i - 1] > 2000:
        clusters.append((pos[start], pos[i - 1], i - start))
        start = i
print(f'{len(clusters)} clusters (gap > 2000 ops):')
for c in clusters[:40]:
    print(f'  ops {c[0]:,} .. {c[1]:,}: {c[2]} gates')


def show(i):
    for j in range(max(0, i - a.ctx), min(n, i + a.ctx + 1)):
        o = ops[j]
        nm = NAMES[o['code']]
        cond = f' if b{o["cb"]}' if o['cond'] else ''
        args = {'X': 1, 'Z': 1, 'R': 1, 'NEG': 0, 'HMR': 1, 'CX': 2, 'CZ': 2, 'SWAP': 2, 'CCX': 3, 'CCZ': 3,
                'CSWAP': 3}.get(nm, 3)
        ql = ' '.join(f'q{o[k]}' for k in ('a', 'b', 'c')[:args])
        extra = f' b{o["b"]}' if nm == 'HMR' else ''
        mark = '  <==' if j == i else ''
        print(f'    {j:,} {nm} {ql}{extra}{cond}{mark}')


for c in clusters[:a.max]:
    print(f'--- cluster starting at {c[0]:,}')
    show(int(c[0]))
