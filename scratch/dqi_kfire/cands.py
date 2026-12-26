"""cands.py (26.12, scratch/dqi_kfire): Toffoli-like gates of a DQI circuit that never fire on normal shots.

A CCX fires when both controls are 1 (stats column 3), a CCZ when all three are 1 (column 4).  A gate that never
fires leaves the state unchanged, so removing it changes nothing on those shots and saves its executed count.
Reads dqisim --stats files (normal and --stress) and the op file for gate types and op indices.

    python cands.py circuit.ops normal_stats.bin stress_stats.bin [out.tsv]
"""
import sys
import numpy as np

ops_path, nor_path, str_path = sys.argv[1:4]
out = sys.argv[4] if len(sys.argv) > 4 else None
with open(ops_path, 'rb') as f:
    n = int(np.frombuffer(f.read(8), np.uint64)[0])
    nq, nb, ns, ne = np.frombuffer(f.read(16), np.uint32)
    for _ in range(int(ns) + int(ne)):
        k = int(np.frombuffer(f.read(4), np.uint32)[0]); f.seek(4 * k, 1)
    off = f.tell()
dt = np.dtype([('code', 'u1'), ('cond', 'u1'), ('pad', '<u2'), ('a', '<u4'), ('b', '<u4'), ('c', '<u4'), ('cb', '<u4')])
ops = np.memmap(ops_path, dtype=dt, mode='r', offset=off, shape=(n,))
code = np.asarray(ops['code'])
tof = np.where((code == 2) | (code == 5) | (code == 7))[0]


def load(p):
    a = np.fromfile(p, dtype=np.uint64); m, sh = int(a[0]), int(a[1])
    return sh, a[2:2 + 6 * m].reshape(m, 6).astype(np.int64)


shn, sn = load(nor_path); shs, ss = load(str_path)
assert len(sn) == len(tof), (len(sn), len(tof))
typ = code[tof]
fire_n = np.where(typ == 2, sn[:, 3], np.where(typ == 5, sn[:, 4], -1))
fire_s = np.where(typ == 2, ss[:, 3], np.where(typ == 5, ss[:, 4], -1))
act_n = sn[:, 0]
cand = np.where((fire_n == 0) & (act_n > 0))[0]
print(f'ops {n}, Toffoli-like {len(tof)} (CCX {np.sum(typ == 2)}, CCZ {np.sum(typ == 5)}, CSWAP {np.sum(typ == 7)})')
print(f'normal shots {shn}: never firing {len(cand)} gates, executed {act_n[cand].sum() / shn:.2f} a shot')
fs = fire_s[cand]
print(f'  of these, firing in stress ({shs} shots): {np.sum(fs > 0)}; never firing in stress either: {np.sum(fs == 0)} '
      f'(executed {act_n[cand][fs == 0].sum() / shn:.2f} a shot)')
for lo, hi in [(1, 10), (10, 100), (100, 1000), (1000, 10**9)]:
    sel = (fs >= lo) & (fs < hi)
    print(f'  stress firings in [{lo}, {hi}): {sel.sum()} gates')
if out:
    with open(out, 'w') as g:
        g.write('tid\top\ttype\tactive_n\tfire_n\tactive_s\tfire_s\ta\tb\tc\tcond\n')
        for t in cand:
            o = ops[tof[t]]
            g.write(f'{t}\t{tof[t]}\t{"CCX" if typ[t] == 2 else "CCZ"}\t{act_n[t]}\t{fire_n[t]}\t{ss[t, 0]}\t{fire_s[t]}\t'
                    f'{o["a"]}\t{o["b"]}\t{o["c"]}\t{o["cond"]}\n')
    print('wrote', out)
