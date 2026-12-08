"""Inputs for tools/dqisim.cpp, drawn with the official DQI verifier's own code (verifiers/dqi).

    python tools/dqi_shots.py tables OUT.bin
        weight probabilities and GF(2^12) log tables for dqisim's built-in sampler
    python tools/dqi_shots.py shots OUT.bin N SEED
        N shots from the official sample_shots with numpy default_rng(SEED)
    python tools/dqi_shots.py official-shots CIRCUIT.kmb SALT OUT.bin
        the exact 102,400 shots that the official verify() draws for this file and salt ('' = default)
    python tools/dqi_shots.py verify CIRCUIT.kmb SHOTS.bin SEED
        the official verify() on exactly those shots (for comparison with dqisim)

PYTHONPATH must contain the official kickmix and verifiers directories.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import kickmix as km
from dqi import verify_submission_dqi as V


def spec_tables():
    spec = V.ProblemSpecDQI.benchmark_instance()
    tables = V.FieldTables(km.GF2Field(spec.degree))
    wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    return spec, tables, wp


def write_tables(out):
    spec, t, wp = spec_tables()
    with open(out, 'wb') as f:
        np.array([spec.m, spec.n, spec.degree, len(wp) - 1], dtype=np.int32).tofile(f)
        np.asarray(wp, dtype=np.float64).tofile(f)
        t.antilog.astype(np.int32).tofile(f)
        t.log.astype(np.int32).tofile(f)
    print('tables', spec, 'kmax', len(wp) - 1, 'mean k', float(np.arange(len(wp)) @ wp))


def write_shots(out, n, seed):
    spec, t, wp = spec_tables()
    syn, mbuc, ph = V.sample_shots(spec, t, np.random.default_rng(seed), n, wp)
    k = np.random.default_rng(seed).choice(len(wp), size=n, p=wp)   # the first draw of sample_shots
    with open(out, 'wb') as f:
        np.array([n], dtype=np.int32).tofile(f)
        syn.astype(np.uint16).tofile(f)
        mbuc.astype(np.uint16).tofile(f)
        ph.astype(np.uint8).tofile(f)
        k.astype(np.uint8).tofile(f)
    print('shots', n, 'seed', seed, 'mean k', float(k.mean()))


def write_official_shots(circuit, salt, out):
    """The exact 102,400 shots the official verify() draws for this circuit file and salt."""
    spec, t, wp = spec_tables()
    c = km.Circuit.from_file(circuit, format='kmb')
    base_seed = V._initial_seed(V._circuit_sha256(c), salt)
    del c
    bs = V.DEFAULT_BATCH_SIZE
    starts = range(0, spec.num_shots, bs)
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)
    parts = {name: open(f'{out}.{name}', 'wb') for name in ('syn', 'mbuc', 'ph', 'k')}
    for i, _ in enumerate(starts):
        rng_seed = int.from_bytes(seeds[i, 0], 'little')
        syn, mbuc, ph = V.sample_shots(spec, t, np.random.default_rng(rng_seed), bs, wp)
        k = np.random.default_rng(rng_seed).choice(len(wp), size=bs, p=wp)
        syn.astype(np.uint16).tofile(parts['syn']); mbuc.astype(np.uint16).tofile(parts['mbuc'])
        ph.astype(np.uint8).tofile(parts['ph']); k.astype(np.uint8).tofile(parts['k'])
    for f in parts.values():
        f.close()
    with open(out, 'wb') as f:
        np.array([spec.num_shots], dtype=np.int32).tofile(f)
        for name in ('syn', 'mbuc', 'ph', 'k'):
            with open(f'{out}.{name}', 'rb') as g:
                while chunk := g.read(1 << 24):
                    f.write(chunk)
    import os
    for name in ('syn', 'mbuc', 'ph', 'k'):
        os.remove(f'{out}.{name}')
    print('official shots for salt', repr(salt), 'base seed', base_seed)


def read_shots(path):
    spec, _, _ = spec_tables()
    with open(path, 'rb') as f:
        n = int(np.fromfile(f, np.int32, 1)[0])
        syn = np.fromfile(f, np.uint16, n * spec.n).reshape(n, spec.n).astype(np.int64)
        mbuc = np.fromfile(f, np.uint16, n * spec.m).reshape(n, spec.m).astype(np.int64)
        ph = np.fromfile(f, np.uint8, n).astype(bool)
    return syn, mbuc, ph


def run_verify(circuit, shots, seed):
    spec, _, _ = spec_tables()
    syn, mbuc, ph = read_shots(shots)
    spec = V.ProblemSpecDQI.benchmark_instance(num_shots=len(ph))
    c = km.Circuit.from_file(circuit, format='kmb')
    r = V.verify(c, spec, seed=seed, shots=(syn, mbuc, ph), batch_size=256, max_workers=2)
    print(json.dumps({k: r[k] for k in ('value_errors', 'phase_errors', 'toffoli_count', 'verified_shots')}))
    n = r['verified_shots']
    print('per-shot op counts:', json.dumps({k: round(v / n, 3) for k, v in sorted(r['shot_operation_counts'].items())}))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tables':
        write_tables(sys.argv[2])
    elif cmd == 'shots':
        write_shots(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == 'official-shots':
        write_official_shots(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'verify':
        run_verify(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
