"""lbforensics (26.12): which public components do the leaders pick up?  Score history of the top teams across saved
leaderboard snapshots, with each jump's ratio matched against the ratios of known public improvements.

    python lbforensics.py SNAP1.csv SNAP2.csv ... [--top 60] [--tol 2e-6]

overall = (prod REF/cost)^(1/3), so a public change of one task's cost from c0 to c1 multiplies every team's score that
adopts it by (c0/c1)^(1/3), whatever the team's other two tasks are.  Scores are shown to 5 decimals, so a ratio is
known to about +-3e-7 near 35.
"""
import argparse, csv, re, sys
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('csv', nargs='+'); ap.add_argument('--top', type=int, default=60); ap.add_argument('--tol', type=float, default=2e-6)
a = ap.parse_args()

# known public steps: (label, old cost, new cost) per task, from the public notebooks' verifier logs
STEPS = [
    ('inv 469dd662->46a17a42', 58867.68349, 58696.60497),
    ('inv 46a17a42->064a11bf (V30)', 58696.60497, 58597.43863),
    ('inv 469dd662->064a11bf', 58867.68349, 58597.43863),
    ('inv 064a11bf->4638f8b9 (V36)', 58597.43863, 58588.46890),
    ('inv 4638f8b9->parA', 58588.46890, 58583.96890),
    ('inv 064a11bf->parA', 58597.43863, 58583.96890),
    ('inv d7c2b757->469dd662', 59153.34132, 58867.68349),
    ('inv 3366a5da->d7c2b757', 59181.65409, 59153.34132),
    ('dqi a245d193->8cc4841a', 304625232433.0, 304591841522.07),
    ('dqi 8cc4841a->f49a1192', 304591841522.07, 304509667136.71),
    ('dqi f49a1192->a2171054', 304509667136.71, 304329311438.92),
    ('dqi a245d193->f49a1192', 304625232433.0, 304509667136.71),
    ('dqi a245d193->a2171054', 304625232433.0, 304329311438.92),
    ('dqi f49a1192->316ce3d9', 304509667136.71, 304327279526.42),
    ('dqi e00da566 vs f49a1192', 304509667136.71, 304334620737.56),
    ('chem 92fac6c1->0e15f350 (-6 CCX)', 244109794.93689, 243995920.05198),
    ('chem 0e15f350->kt (-7 CCX)', 243995920.05198, 243730211.98258),
    ('chem 92fac6c1->kt', 244109794.93689, 243730211.98258),
    ('one DQI failure (R)', 1.0, 1.0 / 1.0047),
]
RATIOS = [(lab, (c0 / c1) ** (1 / 3)) for lab, c0, c1 in STEPS]

snaps = []
for p in a.csv:
    m = re.search(r'(\d{4}-\d\d-\d\dT\d\d[:_]\d\d)', p)
    stamp = m.group(1).replace('_', ':') if m else p
    rows = {}
    with open(p, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            try:
                rows[r['TeamId']] = (float(r['Score']), r['TeamName'], r['TeamMemberUserNames'], r['LastSubmissionDate'], int(r['Rank']))
            except (ValueError, KeyError):
                pass
    snaps.append((stamp, rows))
snaps.sort()
last = snaps[-1][1]
top = sorted(last, key=lambda t: last[t][4])[:a.top]

def match(r):
    best = []
    for lab, q in RATIOS:
        if abs(r - q) <= a.tol:
            best.append(lab)
    # products of two steps (two components changed between snapshots)
    if not best:
        for i, (l1, q1) in enumerate(RATIOS):
            for l2, q2 in RATIOS[i + 1:]:
                if abs(r - q1 * q2) <= a.tol:
                    best.append(l1 + ' + ' + l2)
    return best

for t in top:
    s, name, mem, lastsub, rank = last[t]
    hist = []
    for stamp, rows in snaps:
        if t in rows and (not hist or rows[t][0] != hist[-1][1]):
            hist.append((stamp, rows[t][0]))
    print(f'#{rank:3d} {s:9.5f} {name[:28]:28s} [{mem[:60]}] last {lastsub}')
    for (st0, s0), (st1, s1) in zip(hist, hist[1:]):
        r = s1 / s0
        m = match(r)
        print(f'        {st0} {s0:9.5f} -> {st1} {s1:9.5f}  ratio {r:.7f}  {"; ".join(m) if m else ""}')
