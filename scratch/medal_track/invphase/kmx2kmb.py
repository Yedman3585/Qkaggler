"""kmx2kmb (26.12): python kmx2kmb.py in.kmx out.kmb  (kickmix round trip; prints the op count)."""
import sys
import kickmix as km
c = km.Circuit.from_file(sys.argv[1], format='kmx')
c.to_file(sys.argv[2], format='kmb')
print('written', sys.argv[2])
