"""Export a DQI .kmb to kmx text and compile it to a dqisim op file (read-only on the circuit).

    python tools/dqi_export_ops.py CIRCUIT.kmb OUT.ops [--dqisim PATH]   # PYTHONPATH = kickmix + verifiers
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import kickmix as km


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--dqisim', type=Path, default=Path.home() / 'ds' / 'dqisim')
    ap.add_argument('--keep-kmx', type=Path)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=a.out.parent) as d:
        text = Path(a.keep_kmx) if a.keep_kmx else Path(d) / 'circuit.kmx'
        c = km.Circuit.from_file(str(a.circuit), format='kmb')
        print('declared qubits', c.num_qubits, flush=True)
        c.to_file(str(text), format='kmx')
        del c
        subprocess.run([str(a.dqisim), 'compile', str(text), str(a.out)], check=True)


if __name__ == '__main__':
    main()
