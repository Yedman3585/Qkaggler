"""Focused tests for the conservative commuting cancellation rules."""
import tempfile
from pathlib import Path
from dqi_frontier_pair_search import parse, rewrite
import kickmix as km


def run():
    assert parse('CX q0 q1 if b0\n') is None
    assert parse('HMR q2 b0\n') is None
    assert parse('CCX q0 q0 q1\n') is None
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / 'in.kmx', Path(tmp) / 'out.kmx'
        src.write_text('REGISTER r0 "S0"\nCX q0 q1\nX q5\nCX q0 q1\nX q2\nCX q2 q3\nX q2\nX q7\nHMR q7 b0\nX q7\n')
        assert rewrite(src, dst, 8) == {'CX': 1}
        assert dst.read_text() == 'REGISTER r0 "S0"\nX q5\nX q2\nCX q2 q3\nX q2\nX q7\nHMR q7 b0\nX q7\n'
        before, after = Path(tmp) / 'before.kmx', Path(tmp) / 'after.kmx'
        b = km.CircuitBuilder()
        q = b.create_quantum_register(4, name='q')
        b.cx(q[0], q[1]); b.x(q[3]); b.cx(q[0], q[1])
        b.ccx(q[0], q[1], q[2]); b.z(q[3]); b.ccx(q[0], q[1], q[2])
        original = b.finish_circuit()
        original.to_file(str(before), format='kmx')
        assert rewrite(before, after, 8) == {'CX': 1, 'CCX': 1}
        reduced = km.Circuit.from_file(str(after), format='kmx')
        for c in (original, reduced):
            sim = km.Simulator(batch_size=16, seed=25)
            sim.use_same_registers_as(c)
            for i in range(16): sim.write_within_shot('q', i, i)
            sim.do(c)
            values = [sim.read_within_shot('q', i, out=int) for i in range(16)]
            phases = sim.read_phase_flipped_across_shots().tolist()
            if c is original: expected = (values, phases)
            else: assert (values, phases) == expected
    print('commutation, shared-wire and HMR barriers: PASS')


if __name__ == '__main__': run()
