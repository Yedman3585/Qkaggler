import sys
sys.path.insert(0, sys.argv[1])
from blockdep import parse
ops, xq = parse(sys.argv[2])
lo = int(sys.argv[3]); recs = [int(t) for t in sys.argv[4].split(',')]
for r in recs:
    w = [i for i, o in enumerate(ops) if (o[0] == 'HMR' and o[1][1] == r) or (o[0].startswith('BIT_') and o[1][0] == r)]
    u = [i for i, o in enumerate(ops) if o[2] == r]
    print(f'b{r}: written {w[:12]} used {[i for i in u if i >= lo][:8]} (uses after {lo}: {sum(i >= lo for i in u)}) first uses {u[:6]}')
