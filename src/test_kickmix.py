#!/usr/bin/env python3
"""Quick smoke test for kickmix installation.

Verifies that kickmix is properly installed and all key operations work.
Run this after setup to confirm the environment is ready.

Usage:
    python3 src/test_kickmix.py
"""

import sys
import traceback


def test_basic_circuit():
    """Test basic circuit creation and statistics."""
    import kickmix as km

    c = km.Circuit("""
        CCX q0 q1 q2
        CX q0 q1
        X q0
        HMR q2 b0
        Z_POW q0 0.25 if b0
    """)

    stats = c.operation_statistics()
    assert stats.num_toffoli_like == 1, f"Expected 1 Toffoli, got {stats.num_toffoli_like}"
    assert stats.num_instructions == 5, f"Expected 5 instructions, got {stats.num_instructions}"
    assert c.num_qubits == 3
    print("  [OK] Basic circuit creation and statistics")


def test_circuit_builder():
    """Test CircuitBuilder with registers and operations."""
    import kickmix as km

    builder = km.CircuitBuilder()
    a = builder.create_quantum_register(4, name="a")
    b = builder.create_quantum_register(4, name="b")

    # Addition
    builder.iadd(b, target=a)
    circuit = builder.finish_circuit()

    assert circuit.num_qubits >= 8  # May use ancillas
    stats = circuit.operation_statistics()
    assert stats.num_instructions > 0
    print(f"  [OK] CircuitBuilder iadd: {stats.num_toffoli_like} Toffolis, {circuit.num_qubits} qubits")


def test_simulator():
    """Test simulator with a simple circuit."""
    import kickmix as km

    builder = km.CircuitBuilder()
    a = builder.create_quantum_register(4, name="a")
    b = builder.create_quantum_register(4, name="b")
    builder.iadd(b, target=a)
    circuit = builder.finish_circuit()

    sim = km.Simulator(batch_size=4)
    sim.use_same_registers_as(circuit)

    # Test: 3 + 5 = 8
    sim.write_within_shot("a", 0, 3)
    sim.write_within_shot("b", 0, 5)

    # Test: 7 + 9 = 16 mod 16 = 0
    sim.write_within_shot("a", 1, 7)
    sim.write_within_shot("b", 1, 9)

    sim.do(circuit)

    result0 = sim.read_within_shot("a", 0, out=int)
    result1 = sim.read_within_shot("a", 1, out=int)

    assert result0 == 8, f"3 + 5 = {result0}, expected 8"
    assert result1 == 0, f"7 + 9 mod 16 = {result1}, expected 0"
    print("  [OK] Simulator addition verification")


def test_gf2_arithmetic():
    """Test GF(2^m) field arithmetic."""
    import kickmix as km

    field = km.GF2Field(8)  # GF(2^8)

    # Test multiplication
    builder = km.CircuitBuilder()
    lhs = builder.create_quantum_register(8, name="lhs")
    rhs = builder.create_quantum_register(8, name="rhs")
    product = builder.init_gf2_mul(lhs, rhs)
    circuit = builder.finish_circuit()

    stats = circuit.operation_statistics()
    print(f"  [OK] GF(2^8) multiplication: {stats.num_toffoli_like} Toffolis, {circuit.num_qubits} qubits")


def test_gf2_division_with_scaffold():
    """Test scaffold-based GF2 division (key DQI optimization)."""
    import kickmix as km

    builder = km.CircuitBuilder()
    lhs = builder.create_quantum_register(8, name="lhs")
    rhs = builder.create_quantum_register(8, name="rhs")

    # With scaffold: keeps intermediates for cheaper uncomputation
    quotient, scaffold = builder.init_gf2_div_with_scaffold(lhs, rhs)

    circuit_scaffold = builder.finish_circuit()
    stats_scaffold = circuit_scaffold.operation_statistics()

    # Without scaffold
    builder2 = km.CircuitBuilder()
    lhs2 = builder2.create_quantum_register(8, name="lhs")
    rhs2 = builder2.create_quantum_register(8, name="rhs")
    quotient2 = builder2.init_gf2_div(lhs2, rhs2)

    circuit_normal = builder2.finish_circuit()
    stats_normal = circuit_normal.operation_statistics()

    print(f"  [OK] GF2 div normal:   {stats_normal.num_toffoli_like} Toffolis, {circuit_normal.num_qubits} qubits")
    print(f"  [OK] GF2 div scaffold: {stats_scaffold.num_toffoli_like} Toffolis, {circuit_scaffold.num_qubits} qubits (scaffold={len(scaffold)} qubits)")


def test_lookup():
    """Test quantum table lookup."""
    import kickmix as km

    builder = km.CircuitBuilder()
    address = builder.create_quantum_register(3, name="address")
    target = builder.create_quantum_register(5, name="target")

    table = [2, 3, 5, 7, 11, 13, 17, 19]
    builder.init_lookup(table=table, address=address, target=target)
    circuit = builder.finish_circuit()

    # Verify with simulator
    sim = km.Simulator(batch_size=8)
    sim.use_same_registers_as(circuit)
    for a in range(8):
        sim.write_within_shot("address", a, a)
    sim.do(circuit)

    for a in range(8):
        result = sim.read_within_shot("target", a, out=int)
        assert result == table[a], f"lookup[{a}] = {result}, expected {table[a]}"

    stats = circuit.operation_statistics()
    print(f"  [OK] Lookup table (8 entries): {stats.num_toffoli_like} Toffolis, {circuit.num_qubits} qubits")


def test_unary_iteration():
    """Test unary iteration (key for multi-controlled operations)."""
    import kickmix as km

    builder = km.CircuitBuilder()
    address = builder.create_quantum_register(3, name="address")
    target = builder.create_quantum_register(1, name="target")

    # Flip target for addresses 2 and 5
    with builder.unary_iteration(address, range(8)) as it:
        for addr_val, match_qubit in it:
            if addr_val in (2, 5):
                builder.cx(match_qubit, target[0])

    circuit = builder.finish_circuit()

    sim = km.Simulator(batch_size=8)
    sim.use_same_registers_as(circuit)
    for a in range(8):
        sim.write_within_shot("address", a, a)
    sim.do(circuit)

    for a in range(8):
        result = sim.read_within_shot("target", a, out=int)
        expected = 1 if a in (2, 5) else 0
        assert result == expected, f"unary_iter[{a}] = {result}, expected {expected}"

    stats = circuit.operation_statistics()
    print(f"  [OK] Unary iteration: {stats.num_toffoli_like} Toffolis, {circuit.num_qubits} qubits")


def test_hmr_uncomputation():
    """Test HMR-based measurement uncomputation with phase fixup."""
    import kickmix as km

    # Pattern: compute AND, uncompute with HMR + CZ
    builder = km.CircuitBuilder()
    q = builder.create_quantum_register(3, name="q")
    b = builder.alloc_bits(1)

    # Compute q[2] = q[0] AND q[1]
    builder.init_and(q[0], q[1], q[2])

    # Uncompute using HMR (measurement-based)
    builder.hmr(q[2], b[0])
    # Phase fixup: CZ(q0, q1) conditioned on measurement result b[0]
    builder.push_condition(b[0])
    builder.cz(q[0], q[1])
    builder.pop_condition()

    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()

    # The HMR pattern uses 1 CCX (for init_and) + 0 for uncompute
    # vs. 2 CCX if we did compute + uncompute
    print(f"  [OK] HMR uncompute: {stats.num_toffoli_like} Toffolis (vs 2 without HMR)")


def test_file_io(tmp_dir="/tmp"):
    """Test circuit file I/O in both formats."""
    import kickmix as km
    import tempfile
    import os

    circuit = km.Circuit("""
        REGISTER r0 "test_reg"
        APPEND_TO_REGISTER q0 r0
        APPEND_TO_REGISTER q1 r0
        CCX q0 q1 q2
        HMR q2 b0
        CZ q0 q1 if b0
    """)

    with tempfile.TemporaryDirectory() as tmpdir:
        # KMX (text)
        kmx_path = os.path.join(tmpdir, "test.kmx")
        circuit.to_file(kmx_path)
        loaded_kmx = km.Circuit.from_file(kmx_path)
        assert loaded_kmx == circuit

        # KMB (binary)
        kmb_path = os.path.join(tmpdir, "test.kmb")
        circuit.to_file(kmb_path, format="kmb")
        loaded_kmb = km.Circuit.from_file(kmb_path)
        assert loaded_kmb == circuit

        kmb_size = os.path.getsize(kmb_path)
        kmx_size = os.path.getsize(kmx_path)

    print(f"  [OK] File I/O: KMX={kmx_size}B, KMB={kmb_size}B")


def main():
    print("Testing kickmix installation...\n")

    tests = [
        ("Basic circuit", test_basic_circuit),
        ("CircuitBuilder", test_circuit_builder),
        ("Simulator", test_simulator),
        ("GF(2^m) arithmetic", test_gf2_arithmetic),
        ("GF2 division + scaffold", test_gf2_division_with_scaffold),
        ("Lookup table", test_lookup),
        ("Unary iteration", test_unary_iteration),
        ("HMR uncomputation", test_hmr_uncomputation),
        ("File I/O", test_file_io),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"  [FAIL] {name}: {e}")
            traceback.print_exc()

    print(f"\n{'='*50}")
    print(f"Results: {passed}/{passed + failed} tests passed")
    if failed:
        print(f"  {failed} test(s) FAILED")
        sys.exit(1)
    else:
        print("  All tests passed! Environment is ready.")
        sys.exit(0)


if __name__ == '__main__':
    main()
