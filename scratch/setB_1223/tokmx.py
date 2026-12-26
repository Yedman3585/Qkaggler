"""kmb -> kmx text (for tools/dqi_rehash.py).    python tokmx.py IN.kmb OUT.kmx"""
import sys
import kickmix as km
c = km.Circuit.from_file(sys.argv[1], format='kmb')
print('qubits', c.num_qubits, flush=True)
c.to_file(sys.argv[2], format='kmx')
print('wrote', sys.argv[2])
