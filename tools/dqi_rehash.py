"""Make a byte-different copy of a DQI circuit with the same behaviour and cost (an independent private-salt draw).

The verifier seeds its shots from the file's SHA-256, so two files that differ only by a no-op get independent test
shots.  This appends `X q; X q` (identity) on one syndrome qubit `--repeat` times to the kmx text and writes kmb.

    python tools/dqi_rehash.py CIRCUIT.kmx OUT.kmb [--repeat 1]    # PYTHONPATH = kickmix
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

import kickmix as km


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--qubit', default='q214')
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=a.out.parent) as d:
        text = Path(d) / 'variant.kmx'
        with open(a.kmx, 'rb') as src, open(text, 'wb') as dst:
            shutil.copyfileobj(src, dst, 1 << 24)
            dst.write(''.join(f'X {a.qubit}\nX {a.qubit}\n' for _ in range(a.repeat)).encode())
        c = km.Circuit.from_file(str(text), format='kmx')
        print('qubits', c.num_qubits, flush=True)
        c.to_file(str(a.out), format='kmb')
    h = hashlib.sha256(a.out.read_bytes()).hexdigest()
    print('wrote', a.out, h)


if __name__ == '__main__':
    main()
