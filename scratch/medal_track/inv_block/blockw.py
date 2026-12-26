import sys
ops = [l.split() for l in open(sys.argv[1])]
a, b = int(sys.argv[2]), int(sys.argv[3])
stack = []
tot = 0.0
nrot = 0
rows = []
for i in range(a, b):
    p = ops[i]
    if not p: continue
    g = p[0]
    w = 0.5 ** len(stack)
    if g == 'PUSH_CONDITION':
        stack.append(p[2]); continue
    if g == 'POP_CONDITION':
        stack.pop(); continue
    cond = 'if' in p
    ww = w * (0.5 if cond else 1.0)
    if g in ('CCX', 'CCZ', 'CSWAP'):
        tot += ww
        rows.append((i, ' '.join(p), ww))
    if g == 'Z_POW':
        nrot += 1
print('toffoli weight %.4f  rotations %d  open conds %d' % (tot, nrot, len(stack)))
if len(sys.argv) > 4:
    for r in rows: print(r)
