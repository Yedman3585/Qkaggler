"""Information content of a chemistry angle-word table (read-only).

    python wordinfo.py RUN_DIR      (RUN_DIR holds angle_k_*.kmb; PYTHONPATH = kickmix : verifiers : verifiers/dfthcsos)

Recovers the words from the loaders with the verifier's own simulator (1 shot per address), then reports per-angle
entropy of the brot-bit words, per-bit bias, and the same for the XOR deltas that the loaders actually write
(delta_k = batch_k xor batch_(k-1)).  The sum of empirical entropies is an upper estimate of the table's
information (rows treated as independent draws per angle).
"""
import sys
from pathlib import Path

import numpy as np

from dfthcsos.scoreinfra.circuits import load_circuits, recover_words_from_circuits


def entropy(col, levels):
    cnt = np.bincount(col, minlength=levels).astype(float)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log2(p)).sum())


run = Path(sys.argv[1])
files = sorted(run.glob('angle_k_*.kmb'), key=lambda f: int(f.stem.split('_')[-1]))
circ = load_circuits([str(f) for f in files], format='kmb')
words, layout, tof = recover_words_from_circuits(circ, num_vectors=1219, num_angles=75, shots_per_address=1, seed=1)
words = np.asarray(words)
brot, J = layout.brot, layout.batch_size
print('words', words.shape, 'brot', brot, 'J', J, 'toffoli (both passes, 1 shot/address)', tof)
levels = 1 << brot
H = np.array([entropy(words[:, t], levels) for t in range(words.shape[1])])
print(f'per-angle entropy: mean {H.mean():.3f} min {H.min():.3f} max {H.max():.3f} bits (of {brot})')
for name, rows in (('one-body rows 0..75', slice(0, 76)), ('two-body rows', slice(76, None))):
    h = np.array([entropy(words[rows, t], levels) for t in range(words.shape[1])])
    print(f'  {name}: mean entropy {h.mean():.3f}')
bits = (words[:, :, None] >> np.arange(brot)) & 1
bias = bits.mean(axis=0)                                   # (75, brot)
hb = -(bias * np.log2(np.clip(bias, 1e-12, 1)) + (1 - bias) * np.log2(np.clip(1 - bias, 1e-12, 1)))
print('per-bit entropy by bit position (LSB..MSB), mean over angles:', np.round(hb.mean(axis=0), 3))
# deltas as loaded: batch k = angles k*J .. k*J+J-1, packed into one integer per row
pad = np.zeros((words.shape[0], J * int(np.ceil(words.shape[1] / J))), dtype=np.int64)
pad[:, :words.shape[1]] = words
batches = pad.reshape(words.shape[0], -1, J)
delta = batches.copy()
delta[:, 1:, :] ^= batches[:, :-1, :]
Hd = np.array([[entropy(delta[:, k, j], levels) for j in range(J)] for k in range(delta.shape[1])])
print(f'delta words entropy: mean {Hd.mean():.3f} bits; batch 0 {Hd[0].mean():.3f}')
tot = H.sum() * words.shape[0]
print(f'table: {words.size * brot:,} bits; empirical-entropy estimate {tot:,.0f} bits ({tot / (words.size * brot):.3f})')
# repeated rows / words
uniq_rows = len({tuple(r) for r in words})
print('distinct rows', uniq_rows, 'of', words.shape[0])
