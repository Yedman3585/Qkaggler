"""Compare conditional quotient accumulation primitives, including divisor zero."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kickmix'))
import kickmix as km
from dqi_gf12_multiplier_probe import formula, tower42_shared_control_xor


def build(terms, alternative):
    b = km.CircuitBuilder()
    lhs = b.create_quantum_register(12, name='lhs')
    rhs = b.create_quantum_register(12, name='rhs')
    target = b.create_quantum_register(12, name='target')
    ctrl = b.create_quantum_register(1, name='ctrl')[0]
    gf = km.GF2Field(12)
    if alternative:
        inv, scaffold = b.init_gf2_inverse_with_scaffold(rhs, field=gf)
        tower42_shared_control_xor(b, lhs, inv, target, ctrl, terms)
        b.del_gf2_inverse_with_scaffold(rhs, target=inv, scaffold=scaffold, field=gf)
        b.free(scaffold + inv)
    else:
        ratio, scaffold = b.init_gf2_div_with_scaffold(lhs, rhs, field=gf)
        b.gf2_iadd(ratio, target=target, field=gf, control=ctrl)
        b.del_gf2_div_with_scaffold(lhs, rhs, target=ratio, scaffold=scaffold, field=gf)
        b.free(scaffold + ratio)
    return b.finish_circuit()


def sample(c, cases, seed):
    sim = km.Simulator(batch_size=len(cases), seed=seed)
    sim.use_same_registers_as(c)
    for i, (a, d, target, control) in enumerate(cases):
        for name, val in (('lhs', a), ('rhs', d), ('target', target), ('ctrl', control)):
            sim.write_within_shot(name, i, val)
    sim.do(c)
    if sim.read_phase_flipped_across_shots().any(): raise AssertionError('phase')
    if sim.read_across_shots(km.array([km.q(i) for i in range(37, c.num_qubits)])).any(): raise AssertionError('scratch')
    out = []
    for i, (a, d, target, control) in enumerate(cases):
        assert sim.read_within_shot('lhs', i, out=int) == a
        assert sim.read_within_shot('rhs', i, out=int) == d
        assert sim.read_within_shot('ctrl', i, out=int) == control
        out.append(sim.read_within_shot('target', i, out=int))
    return out


def main():
    if len(sys.argv) != 2: raise SystemExit('usage: dqi_gf12_quotient_probe.py REPORT.json')
    terms = formula()
    rng = random.Random(82144)
    cases = [(rng.randrange(4096), rng.randrange(4096), rng.randrange(4096), rng.randrange(2)) for _ in range(1024)]
    cases += [(a, d, 0xA5B, c) for a in (0, 1, 4095) for d in (0, 1, 4095) for c in (0, 1)]
    baseline = build(terms, False)
    candidate = build(terms, True)
    for seed in (1, 999):
        assert sample(baseline, cases, seed) == sample(candidate, cases, seed), 'quotient mismatch'
    rows = [{'implementation': name, 'qubits': c.num_qubits, 'static_toffoli': c.operation_statistics().num_toffoli_like,
             'operations': len(c), 'cases': len(cases), 'measurement_seeds': [1, 999]} for name, c in (('baseline', baseline), ('inverse_shared', candidate))]
    print(json.dumps(rows, indent=2), flush=True)
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'rows': rows, 'status': 'sampled-pass', 'note': 'relative to kickmix baseline, including zero; full DQI verifier not run'}, indent=2) + '\n')


if __name__ == '__main__': main()
