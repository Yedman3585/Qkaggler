"""Static Toffoli count of the DQI circuit per tagged section.

Read-only.  Exports the circuit as text to a temporary file (about 2.2 GB on
the milestone), streams it, and counts CCX/CCZ/CSWAP between the circuit's
INFO_TAG "@enter:NAME" / "@exit:NAME" markers.  Counts are static: a gate under
a condition counts once.

    python tools/profile_dqi.py CIRCUIT.kmb [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import kickmix as km

TAG = re.compile(r'INFO_TAG "@(enter|exit):(.*)"')
TOFFOLI_LIKE = ('CCX', 'CCZ', 'CSWAP')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('circuit', type=Path)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()

    toffoli: Counter = Counter()
    instructions: Counter = Counter()
    entries: Counter = Counter()
    stack: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        text = Path(folder) / 'circuit.kmx'
        km.Circuit.from_file(args.circuit, format='kmb').to_file(str(text), format='kmx')
        with text.open() as handle:
            for line in handle:
                op = line.split(' ', 1)[0].strip()
                if op == 'INFO_TAG':
                    found = TAG.search(line)
                    if found:
                        kind, name = found.groups()
                        if kind == 'enter':
                            stack.append(name)
                            entries['/'.join(stack)] += 1
                        else:
                            if not stack or stack[-1] != name:
                                raise ValueError(f'unbalanced tag {line.strip()}')
                            stack.pop()
                    continue
                path = '/'.join(stack) or '(outside tags)'
                instructions[path] += 1
                if op in TOFFOLI_LIKE:
                    toffoli[path] += 1

    total = sum(toffoli.values())
    print(f"{'section':55s} {'entries':>7s} {'Toffoli':>8s} {'share':>6s} {'instructions':>13s}")
    for path in instructions:
        print(f'{path:55s} {entries[path]:7d} {toffoli[path]:8d} {100 * toffoli[path] / total:5.1f}% '
              f'{instructions[path]:13d}')
    print(f'total static Toffoli {total}')
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({'total': total, 'sections': {
            p: {'entries': entries[p], 'toffoli': toffoli[p], 'instructions': instructions[p]}
            for p in instructions}}, indent=1) + '\n')


if __name__ == '__main__':
    main()
