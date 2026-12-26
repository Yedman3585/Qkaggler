"""Screen a DQI ops file + dqisim --stats for Toffoli-like gates that look free (read-only).

For every CCX: active shots, and whether its target equalled a&b on every active shot (a pure uncompute: it can become
HMR t -> m; CZ a b if m, saving one Toffoli per active shot).  Also: CCX whose controls never both are 1 (ab == 0:
the AND is identically 0, gate does nothing), and CCZ whose product abc is never 1.

    python dqi_uncompute_screen.py circuit.ops stats.bin
"""
import sys
import numpy as np

ops_path, stats_path = sys.argv[1], sys.argv[2]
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
CCX, CCZ, CSWAP = 2, 5, 7
tof_idx = np.flatnonzero((code == CCX) | (code == CCZ) | (code == CSWAP))
st = np.fromfile(stats_path, dtype='<u8')
ntof, shots = int(st[0]), int(st[1])
S = st[2:].reshape(ntof, 6)
assert ntof == len(tof_idx), (ntof, len(tof_idx))
kind = code[tof_idx]
active = S[:, 0]
print(f'ops {n:,}  toffoli-like {ntof:,}  shots {shots}')
for name, c in (('CCX', CCX), ('CCZ', CCZ), ('CSWAP', CSWAP)):
    m = kind == c
    print(f'{name:5s} static {m.sum():9,d}  executed/shot {active[m].sum() / shots:12.2f}')
always = active == shots
never = active == 0
part = ~always & ~never
print(f'always-active {always.sum():,}  never {never.sum():,}  partial {part.sum():,} '
      f'(executed/shot of partial {active[part].sum() / shots:.2f})')
ccx = kind == CCX
unc = ccx & (active > 0) & (S[:, 4] == 0)
print(f'CCX pure uncompute (t == a&b on every active shot): {unc.sum():,} gates, '
      f'{active[unc].sum() / shots:.2f} Toffolis/shot')
zero = ccx & (active > 0) & (S[:, 3] == 0)
print(f'CCX with a&b never 1 on active shots: {zero.sum():,} gates, {active[zero].sum() / shots:.2f} /shot')
ccz = kind == CCZ
zz = ccz & (active > 0) & (S[:, 4] == 0)
print(f'CCZ with abc never 1: {zz.sum():,} gates, {active[zz].sum() / shots:.2f} /shot')
# where are the pure uncomputes: conditional or not, and position histogram
cond = np.asarray(ops['cond'])[tof_idx]
print('pure-uncompute CCX by cond flag:', {int(v): int(((cond == v) & unc).sum()) for v in np.unique(cond[unc])} if unc.any() else {})
if unc.any():
    pos = tof_idx[unc]
    hist, edges = np.histogram(pos, bins=20, range=(0, n))
    print('position histogram (20 bins over ops):', hist.tolist())
    np.save(stats_path + '.unc_idx.npy', pos)

# refinement: pure uncomputes whose AND is sometimes 1 (real MBU candidates) vs never 1 (trivial)
real = unc & (S[:, 3] > 0)
triv = unc & (S[:, 3] == 0)
print(f'pure uncompute with ab sometimes 1: {real.sum():,} gates, {active[real].sum() / shots:.2f}/shot; '
      f'with ab never 1: {triv.sum():,} gates, {active[triv].sum() / shots:.2f}/shot')
if real.any():
    frac = S[real, 3] / np.maximum(active[real], 1)
    print('  P(ab = 1) among real candidates: min %.4f median %.4f max %.4f' % (frac.min(), np.median(frac), frac.max()))
    np.save(stats_path + '.real_idx.npy', tof_idx[real])
    for i in tof_idx[real][:12]:
        o = ops[i]
        print(f'  op {i:,}: code {o["code"]} cond {o["cond"]} a q{o["a"]} b q{o["b"]} t q{o["c"]}')
