# Find pairs of conditional phase groups (Z/CZ under 'if bX' or inside PUSH_CONDITION if bX ... POP with only Z/CZ)
# that have the same body and different records, with no wire-changing op between them.
import sys
sys.path.insert(0, sys.argv[1])
from blockdep import parse
ops, xq = parse(sys.argv[2])
groups = []  # (start, end, rec, body)
i = 0
n = len(ops)
while i < n:
    nm, ar, c, _ = ops[i]
    if nm == 'PUSH_CONDITION':
        j = i + 1; body = []
        ok = True
        while j < n and ops[j][0] != 'POP_CONDITION':
            if ops[j][0] in ('Z', 'CZ') and ops[j][2] is None: body.append((ops[j][0], tuple(sorted(ops[j][1]))))
            else: ok = False
            j += 1
        if ok and body:
            groups.append((i, j, c, tuple(sorted(body))))
        i = i + 1
        continue
    if nm in ('Z', 'CZ') and c is not None:
        j = i; body = []
        while j < n and ops[j][0] in ('Z', 'CZ') and ops[j][2] == c:
            body.append((ops[j][0], tuple(sorted(ops[j][1])))); j += 1
        groups.append((i, j - 1, c, tuple(sorted(body))))
        i = j
        continue
    i += 1
wirechg = {'X', 'CX', 'CCX', 'SWAP', 'CSWAP', 'HMR', 'R', 'M', 'MR'}
for a in range(len(groups)):
    for b2 in range(a + 1, min(a + 6, len(groups))):
        A, B = groups[a], groups[b2]
        if A[3] == B[3] and A[2] != B[2]:
            between = [ops[k][0] for k in range(A[1] + 1, B[0]) if ops[k][0] in wirechg]
            if not between:
                print(f'ops {A[0]}-{A[1]} if b{A[2]}  and  {B[0]}-{B[1]} if b{B[2]}: body {A[3]}')
