"""Conditional Toffoli weight per condition bit (innermost and outermost), with the HMR that set the bit (inv_hunt, 26.12).
usage: condw.py circ.kmx degen.tsv N"""
import sys, collections
lines = open(sys.argv[1]).read().split('\n')[23:]
w = {}
for l in open(sys.argv[2]):
    p = l.rstrip('\n').split('\t'); w[int(p[0])] = int(p[5]) / int(sys.argv[3])
stack = []; lastH = {}; inner = collections.defaultdict(float); outer = collections.defaultdict(float); ops = collections.defaultdict(list)
for i, l in enumerate(lines):
    t = l.split()
    if not t: continue
    if t[0] == 'HMR': lastH[t[2]] = i
    if t[0] == 'PUSH_CONDITION': stack.append((t[2], lastH.get(t[2]))); continue
    if t[0] == 'POP_CONDITION': stack.pop(); continue
    if i in w:
        cs = list(stack)
        if 'if' in t: b = t[t.index('if') + 1]; cs.append((b, lastH.get(b)))
        if cs:
            key = cs[-1]; inner[key] += w[i]; outer[cs[0]] += w[i]; ops[cs[0]].append(i)
tot = sum(outer.values())
print('total conditional Toffoli weight', round(tot, 3))
for k, v in sorted(outer.items(), key=lambda kv: -kv[1])[:int(sys.argv[4]) if len(sys.argv) > 4 else 40]:
    print(f'outer bit {k[0]} (HMR at {k[1]}): {v:.3f}  ops {ops[k][:6]}{"..." if len(ops[k]) > 6 else ""} n={len(ops[k])}')
