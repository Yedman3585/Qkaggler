import csv, sys
from collections import Counter
def load(p):
    rows = list(csv.DictReader(open(p, encoding='utf-8')))
    return {r['TeamId']: (float(r['Score']), r['TeamName'], r['LastSubmissionDate']) for r in rows}
a, b = load(sys.argv[1]), load(sys.argv[2])
sb = sorted((v[0] for v in b.values()), reverse=True)
n = len(sb); print('teams', len(a), '->', n)
for rank in (1, 5, 10, 21, 100, 200, 250, 282, 300, 400, 565, 600):
    if rank <= n: print(f'rank {rank}: {sb[rank-1]:.5f}')
for thr in (33.9537, 33.9533, 33.95316, 33.94667):
    print(f'> {thr}: {sum(s > thr for s in sb)} (was {sum(v[0] > thr for v in a.values())})')
moved = [(b[t][0], a.get(t, (-1.0,))[0], b[t][1]) for t in b if t not in a or b[t][0] != a[t][0]]
moved.sort(key=lambda r: r[0], reverse=True)
print('changed or new:', len(moved))
for s, old, name in moved[:40]: print(f'  {s:.5f}  from {old}  {name}')
c = Counter(round(s, 5) for s in sb)
print('top blocks:', [(k, v) for k, v in c.most_common(8)])
