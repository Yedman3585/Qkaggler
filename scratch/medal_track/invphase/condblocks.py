# List top-level conditional blocks that contain Toffolis in an invsqrt kmx: position, condition, size, inner HMR count.
import sys
sys.path.insert(0, sys.argv[1])
from blockdep import parse
ops, xq = parse(sys.argv[2])
i = 0; out = []
while i < len(ops):
    if ops[i][0] == 'PUSH_CONDITION':
        d, j = 0, i
        while True:
            if ops[j][0] == 'PUSH_CONDITION': d += 1
            elif ops[j][0] == 'POP_CONDITION':
                d -= 1
                if d == 0: break
            j += 1
        body = ops[i + 1:j]
        nt = sum(o[0] in ('CCX', 'CCZ', 'CSWAP') for o in body)
        if nt:
            nh = sum(o[0] == 'HMR' for o in body)
            conds = sorted({o[2] for o in body if o[2] is not None} | {o[2] for o in body if o[0] == 'PUSH_CONDITION'})
            out.append((i, j, ops[i][2], nt, nh, len(body), conds))
        i = j + 1
    else:
        i += 1
print(len(out), 'blocks with Toffolis')
from collections import Counter
print('Toffolis per block', Counter(o[3] for o in out))
for o in out[:int(sys.argv[3])]:
    print(f'ops {o[0]}-{o[1]} if b{o[2]}: tof {o[3]} hmr {o[4]} len {o[5]} inner conds {o[6][:8]}')
