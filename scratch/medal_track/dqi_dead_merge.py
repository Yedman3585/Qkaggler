"""Merge several dqisim --stats files of one ops file: Toffolis whose AND never fired in any run (read-only).

    python dqi_dead_merge.py circuit.ops stats1.bin [stats2.bin ...]
"""
import sys
import numpy as np

ops_path, paths = sys.argv[1], sys.argv[2:]
with open(ops_path, 'rb') as f:
    n = int(np.frombuffer(f.read(8), '<u8')[0])
    nq, nb, ns, ne = np.frombuffer(f.read(16), '<u4')
    off = 24
    for _ in range(ns + ne):
        k = int(np.frombuffer(f.read(4), '<u4')[0])
        f.read(4 * k)
        off += 4 + 4 * k
dt = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', '<u2'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4')])
ops = np.memmap(ops_path, dtype=dt, mode='r', offset=off, shape=(n,))
code = np.asarray(ops['code'])
tof_idx = np.flatnonzero((code == 2) | (code == 5) | (code == 7))
kind = code[tof_idx]
fired = np.zeros(len(tof_idx), dtype=np.uint64)
active = np.zeros(len(tof_idx), dtype=np.uint64)
total_shots = 0
for p in paths:
    st = np.fromfile(p, dtype='<u8')
    ntof, shots = int(st[0]), int(st[1])
    S = st[2:].reshape(ntof, 6)
    assert ntof == len(tof_idx)
    f_ = np.where(kind == 5, S[:, 4], S[:, 3])  # CCX: ab, CCZ: abc
    fired += f_
    active += S[:, 0]
    total_shots += shots
    print(f'{p}: shots {shots}, never-firing active gates {int(((S[:, 0] > 0) & (f_ == 0)).sum())}')
dead = (active > 0) & (fired == 0)
print(f'all runs ({total_shots} shots): never fired {dead.sum()} gates (CCX {(dead & (kind == 2)).sum()}, '
      f'CCZ {(dead & (kind == 5)).sum()}); executed weight per shot (last run) '
      f'{(active[dead] / total_shots).sum():.2f}')
rare = (active > 0) & (fired > 0) & (fired < active // 1000)
print(f'rare (fire on < 0.1% of active shots): {rare.sum()} gates')
pos = tof_idx[dead]
np.save('dead_pos.npy', pos)
for i in pos[:60]:
    o = ops[i]
    print(f'  op {i:,}  {"CCX" if o["code"] == 2 else "CCZ"} q{o["a"]} q{o["b"]} q{o["c"]}  cond {o["cond"]}')
