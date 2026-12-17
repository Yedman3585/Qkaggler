"""Conservative exact gate cancellation on a pinned competitive DQI circuit.

No stochastic inference: only equal self-inverse unconditional gates separated
by gates on disjoint qubits are canceled. Unknown instructions are barriers.
The official verifier remains mandatory; this is not a score claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kickmix'))
import kickmix as km

PROFILES = {
    'public-33.6': '3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f',
    'seven-controls-33.63922': 'fc9140245ef7491f899466d4bae1c16a91b2321d2163c3579d52abebee0046b6',
}
GATES = {'X': 1, 'Z': 1, 'CX': 2, 'CZ': 2, 'CCX': 3, 'CCZ': 3, 'SWAP': 2, 'CSWAP': 3}
Q = re.compile(r'^q(\d+)$')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def parse(line):
    parts = line.strip().split()
    if not parts or parts[0] not in GATES or len(parts) != GATES[parts[0]] + 1:
        return None
    operands = [Q.fullmatch(token) for token in parts[1:]]
    if any(x is None for x in operands): return None
    qubits = tuple(int(x.group(1)) for x in operands)
    if len(set(qubits)) != len(qubits): return None
    return (parts[0], qubits), frozenset(qubits)


def rewrite(source, destination, window):
    """Stream a bounded commuting window; preserve all non-proven barriers."""
    from collections import deque
    pending = deque()
    counts = Counter()
    def emit(out):
        while pending:
            entry = pending.popleft()
            if entry is not None: out.write(entry[0])
    with source.open('r', encoding='utf-8') as inp, destination.open('x', encoding='utf-8', newline='\n') as out:
        for line in inp:
            parsed = parse(line)
            if parsed is None:
                emit(out); out.write(line); continue
            key, wires = parsed
            match = None
            for idx in range(len(pending) - 1, -1, -1):
                old = pending[idx]
                if old is None: continue
                if old[2] & wires:
                    if old[1] == key: match = idx
                    break
            if match is not None:
                pending[match] = None
                counts[key[0]] += 1
            else:
                pending.append((line, key, wires))
            if len(pending) >= window:
                item = pending.popleft()
                if item is not None: out.write(item[0])
        emit(out)
    return dict(counts)


def run_verifier(circuit, out, label, shots, batch, salt, remaining):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'kickmix'), str(ROOT / 'verifiers')])
    cmd = [sys.executable, '-u', str(ROOT / 'verifiers/dqi/verify_submission_dqi.py'), str(circuit),
           '--num-shots', str(shots), '--batch-size', str(batch), '--max-workers', '1']
    if salt is not None: cmd += ['--salt', salt]
    if shots == 256: cmd += ['--seed', '7', '--log2-delta', '0']
    with (out / f'{label}.stdout').open('w') as stdout, (out / f'{label}.stderr').open('w') as stderr:
        try:
            result = subprocess.run(cmd, env=env, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=remaining)
        except subprocess.TimeoutExpired:
            return {'status': 'TIMEOUT', 'label': label}
    try: receipt = json.loads((out / f'{label}.stdout').read_text())
    except (json.JSONDecodeError, OSError): return {'status': 'ERROR', 'label': label, 'returncode': result.returncode}
    receipt['returncode'] = result.returncode
    (out / f'{label}.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--circuit', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--hours', type=float, default=5.5)
    ap.add_argument('--window', type=int, default=64)
    ap.add_argument('--profile', choices=tuple(PROFILES), default='public-33.6',
                    help='Select the exact pinned source circuit.')
    ap.add_argument('--allow-unpinned', action='store_true', help='Toy testing only, never use for official frontier comparison.')
    args = ap.parse_args()
    if args.hours <= 0 or not 1 <= args.window <= 1024: ap.error('positive hours and window in 1..1024 required')
    if not args.circuit.is_file(): ap.error('missing circuit')
    sha = digest(args.circuit)
    expected = PROFILES[args.profile]
    if sha != expected and not args.allow_unpinned: ap.error(f'unexpected circuit sha256 for {args.profile}: {sha}')
    args.out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 3600 * args.hours
    manifest = {'input_sha256': sha, 'profile': args.profile, 'expected_frontier': expected, 'window': args.window, 'hours': args.hours,
                'candidate_emitted': False, 'status': 'started'}
    def save(): (args.out / 'summary.json').write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    # This potentially memory-intensive official full control runs before any
    # rewriting; errors/OOM are not mistaken for PASS or search completion.
    print('=== official baseline default ===', flush=True)
    baseline = run_verifier(args.circuit, args.out, 'baseline-default', 102400, 256, None, max(.01, deadline-time.monotonic()))
    manifest['baseline'] = {k: baseline.get(k) for k in ('status', 'score', 'returncode')}; save()
    if baseline.get('status') != 'PASS' or baseline.get('returncode') != 0:
        manifest['status'] = 'baseline_failed_or_interrupted'; save(); return 1
    if time.monotonic() >= deadline:
        manifest['status'] = 'deadline_after_baseline'; save(); return 0
    print('=== export KMX (requires extra RAM and disk) ===', flush=True)
    src = args.out / 'baseline.kmx'
    c = km.Circuit.from_file(str(args.circuit), format='kmb')
    c.to_file(str(src), format='kmx')
    del c
    dst = args.out / 'candidate.kmx'
    print('=== exact commuting cancellation ===', flush=True)
    counts = rewrite(src, dst, args.window)
    manifest['pairs_removed'] = counts; save()
    print(json.dumps({'pairs_removed': counts}), flush=True)
    if not counts:
        manifest['status'] = 'no_candidate'; save(); return 0
    if time.monotonic() >= deadline:
        manifest['status'] = 'deadline_before_candidate'; save(); return 0
    candidate = args.out / 'candidate.kmb'
    c = km.Circuit.from_file(str(dst), format='kmx')
    c.to_file(str(candidate), format='kmb')
    del c
    manifest['candidate_emitted'] = True
    manifest['candidate_sha256'] = digest(candidate); save()
    for label, shots, batch, salt in [('screen', 256, 16, None), ('default', 102400, 256, None),
                                       ('s1', 102400, 256, 's1'), ('s2', 102400, 256, 's2')]:
        remaining = deadline-time.monotonic()
        if remaining <= 0: manifest['status'] = 'deadline_before_' + label; save(); return 0
        print('=== candidate', label, '===', flush=True)
        receipt = run_verifier(candidate, args.out, 'candidate-' + label, shots, batch, salt, remaining)
        manifest.setdefault('candidate_results', {})[label] = {k: receipt.get(k) for k in ('status', 'score', 'returncode')}; save()
        if receipt.get('status') != 'PASS' or receipt.get('returncode') != 0:
            manifest['status'] = 'candidate_failed_' + label; save(); return 1
    manifest['status'] = 'candidate_passed_three_salts'; save()
    return 0


if __name__ == '__main__': raise SystemExit(main())
