"""Compare a 42-term GF(2^12) multiplier against kickmix on basis inputs.

This is a standalone primitive experiment, not a DQI submission. It tests
controlled and uncontrolled target ^= lhs*rhs, with nonzero initial target.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kickmix"))
import kickmix as km

sys.path.insert(0, str(ROOT / "tools" / "dqi_decode"))
from gf4096_tower42 import mul


def formula():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "terms.txt"
        subprocess.run([sys.executable, str(ROOT / "tools/dqi_decode/gf4096_tower42.py"), str(path)], check=True)
        return [tuple(int(x, 16) for x in line.split()) for line in path.read_text().splitlines()]


def tower42_xor(b, lhs, rhs, target, control, terms):
    """Emit a controlled GF(2^12) product with measurement cleanup."""
    a, d, product, gated = b.alloc_qubits(4)
    for amask, bmask, cmask in terms:
        for i in range(12):
            if amask >> i & 1: b.cx(lhs[i], a)
            if bmask >> i & 1: b.cx(rhs[i], d)
        b.init_and(control, a, gated)
        b.init_and(gated, d, product)
        for i in range(12):
            if cmask >> i & 1: b.cx(product, target[i])
        b.del_and(gated, d, product)
        b.del_and(control, a, gated)
        for i in range(12):
            if amask >> i & 1: b.cx(lhs[i], a)
            if bmask >> i & 1: b.cx(rhs[i], d)
    b.free(km.array([a, d, product, gated]))


def tower42_shared_control_xor(b, lhs, rhs, target, control, terms):
    """Gate all lhs bits once, reusing them across 42 products."""
    gated = b.alloc_qubits(12)
    b.init_and(control, lhs, gated)
    a, d, product = b.alloc_qubits(3)
    for amask, bmask, cmask in terms:
        for i in range(12):
            if amask >> i & 1: b.cx(gated[i], a)
            if bmask >> i & 1: b.cx(rhs[i], d)
        b.init_and(a, d, product)
        for i in range(12):
            if cmask >> i & 1: b.cx(product, target[i])
        b.del_and(a, d, product)
        for i in range(12):
            if amask >> i & 1: b.cx(gated[i], a)
            if bmask >> i & 1: b.cx(rhs[i], d)
    b.free(km.array([a, d, product]))
    b.del_and(control, lhs, gated)
    b.free(gated)


def circuit(terms, *, custom, controlled, measurement_cleanup=False, shared_control=False):
    b = km.CircuitBuilder()
    lhs = b.create_quantum_register(12, name="lhs")
    rhs = b.create_quantum_register(12, name="rhs")
    target = b.create_quantum_register(12, name="target")
    ctrl = b.create_quantum_register(1, name="control") if controlled else None
    if not custom:
        b.ixor_gf2_mul(lhs, rhs, target=target, field=km.GF2Field(12), control=ctrl[0] if controlled else True)
    elif shared_control:
        tower42_shared_control_xor(b, lhs, rhs, target, ctrl[0], terms)
    else:
        a, d, product = b.alloc_qubits(3)
        gated = b.alloc_qubits(1)[0] if controlled else None
        for amask, bmask, cmask in terms:
            for i in range(12):
                if amask >> i & 1: b.cx(lhs[i], a)
                if bmask >> i & 1: b.cx(rhs[i], d)
            if controlled:
                if measurement_cleanup: b.init_and(ctrl[0], a, gated)
                else: b.ccx(ctrl[0], a, gated)
            left = gated if controlled else a
            if measurement_cleanup: b.init_and(left, d, product)
            else: b.ccx(left, d, product)
            for i in range(12):
                if cmask >> i & 1: b.cx(product, target[i])
            if measurement_cleanup: b.del_and(left, d, product)
            else: b.ccx(left, d, product)
            if controlled:
                if measurement_cleanup: b.del_and(ctrl[0], a, gated)
                else: b.ccx(ctrl[0], a, gated)
            for i in range(12):
                if amask >> i & 1: b.cx(lhs[i], a)
                if bmask >> i & 1: b.cx(rhs[i], d)
        b.free(km.array([a, d, product, gated]) if controlled else km.array([a, d, product]))
    return b.finish_circuit()


def check(c, controlled):
    # Every pair of basis vectors proves the bilinear truth table; the target
    # starts nonzero to exercise XOR accumulation. Also test control=0.
    cases = [(1 << i, 1 << j, control) for control in ([0, 1] if controlled else [1]) for i in range(12) for j in range(12)]
    rng = random.Random(81023)
    cases.extend((rng.randrange(4096), rng.randrange(4096), rng.randrange(2) if controlled else 1) for _ in range(512))
    sim = km.Simulator(batch_size=len(cases))
    sim.use_same_registers_as(c)
    for s, (a, b, control) in enumerate(cases):
        sim.write_within_shot("lhs", s, a)
        sim.write_within_shot("rhs", s, b)
        sim.write_within_shot("target", s, 0xA5B)
        if controlled: sim.write_within_shot("control", s, control)
    sim.do(c)
    if sim.read_phase_flipped_across_shots().any():
        raise AssertionError("unexpected phase on sampled basis states")
    n_inputs = 37 if controlled else 36
    if c.num_qubits > n_inputs:
        scratch = km.array([km.q(i) for i in range(n_inputs, c.num_qubits)])
        if sim.read_across_shots(scratch).any():
            raise AssertionError("scratch qubits not cleared")
    for s, (a, b, control) in enumerate(cases):
        for name, expected in (("lhs", a), ("rhs", b), ("target", 0xA5B ^ (mul(a, b) if control else 0))):
            actual = sim.read_within_shot(name, s, out=int)
            if actual != expected: raise AssertionError((s, name, actual, expected))
        if controlled and sim.read_within_shot("control", s, out=int) != control: raise AssertionError((s, "control"))
    return len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    terms = formula()
    rows = []
    for controlled in (False, True):
        variants = [("kickmix", False, False, False), ("tower42_ccx", True, False, False), ("tower42_hmr", True, True, False)]
        if controlled: variants.append(("tower42_shared_control", True, True, True))
        for name, custom, measured, shared in variants:
            c = circuit(terms, custom=custom, controlled=controlled, measurement_cleanup=measured, shared_control=shared)
            rows.append({"implementation": name, "controlled": controlled,
                         "cases_passed": check(c, controlled), "qubits": c.num_qubits,
                         "static_toffoli": c.operation_statistics().num_toffoli_like, "operations": len(c)})
            print(rows[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "note": "sampled values, phase and scratch only; full DQI verifier remains required"}, indent=2) + "\n")


if __name__ == "__main__": main()
