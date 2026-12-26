"""Numerical check of the generalised F3, d >= 3 first (21.12.2026).  Uses chart_dmu.py (not modified).

Lemma D covers factorisations over K (d <= 2).  For d >= 3 only Lemma C (n_live >= e) is proven, so the open case is
a late block: a node of degree d*mu >= 6 consumed while the live nodes carry fewer points than the block degree e.
  D3-early  d in {3, 4, 5, 6, 8}, mu in {2, 3}, many live nodes (Lemma C regime) -- control of the regime;
  D3-late   same consumed nodes, one live node with n_live < e points (1, 2 or 3 points, mu_live 2..4);
  D3-run    test_A/test_B on mixed d >= 3 configurations, seeds 1..10.
A counterexample is any stationary (block, live node) pair.
Run: python chart_dmu_d3.py
"""
import random

import chart_dmu as C


def late(d, mu, dl, mul, trials):
    stat = pairs = tr = 0
    emax = 0
    for _ in range(trials):
        nodes = C.config_nodes([(d, mu), (dl, mul)])
        (r, _, f), (rl, _, _) = nodes
        s = C.ppow(r, mu)
        M = C.balanced_block(C.pmod(f, s), s)
        e = max(len(p) - 1 for row in M for p in row)
        emax = max(emax, e)
        pairs += 1
        stat += C.stationary(M, rl)
        tr += C.trace_ok(M, rl)
    return pairs, stat, tr, emax


if __name__ == "__main__":
    tot_pairs = tot_stat = 0
    print("D3-early: consumed (d, mu) with 4 live (2,2) nodes  (pairs, stationary, trace-ok, max entry degree)")
    random.seed(11)
    for d in (3, 4, 5, 6, 8):
        for mu in (2, 3):
            spec = [(d, mu)] + [(2, 2)] * 4
            nodes = C.config_nodes(spec)
            r, _, f = nodes[0]
            s = C.ppow(r, mu)
            M = C.balanced_block(C.pmod(f, s), s)
            res = [C.stationary(M, rj) for rj, _, _ in nodes[1:]]
            trr = [C.trace_ok(M, rj) for rj, _, _ in nodes[1:]]
            e = max(len(p) - 1 for row in M for p in row)
            tot_pairs += len(res); tot_stat += sum(res)
            print(f"  ({d},{mu})  {len(res)}, {sum(res)}, {sum(trr)}, e={e}")
    print("D3-late: one live node with n_live < e  (pairs, stationary, trace-ok, max e)")
    random.seed(12)
    for d in (3, 4, 5, 6, 8):
        for mu in (2, 3):
            for dl, mul in ((1, 2), (1, 4), (2, 2), (3, 2)):
                if dl >= d * mu // 2:
                    continue
                p, st, tr, e = late(d, mu, dl, mul, trials=20)
                tot_pairs += p; tot_stat += st
                print(f"  consume ({d},{mu}) live ({dl},{mul}): {p}, {st}, {tr}, e={e}")
    print("D3-run: full runs, seeds 1..10  (A: pairs, stationary; B: pairs, stationary)")
    specs = {
        "3x2 (6)": [(3, 2)] * 6,
        "0^4 + 3x3 (3) + 4x2 (2)": [(1, 4)] + [(3, 3)] * 3 + [(4, 2)] * 2,
        "6x2 (2) + 3x2 (3)": [(6, 2)] * 2 + [(3, 2)] * 3,
        "8x2 (1) + 5x2 (2) + 2x2 (3)": [(8, 2)] + [(5, 2)] * 2 + [(2, 2)] * 3,
    }
    for name, spec in specs.items():
        a = [0, 0]; b = [0, 0]
        for seed in range(1, 11):
            random.seed(100 + seed)
            pa, sa, _ = C.test_A(spec)
            pb, sb, _, _ = C.test_B(spec)
            a[0] += pa; a[1] += sa; b[0] += pb; b[1] += sb
        tot_pairs += a[0] + b[0]; tot_stat += a[1] + b[1]
        print(f"  {name:<28} A {a[0]}, {a[1]}   B {b[0]}, {b[1]}")
    print(f"TOTAL d>=3 pairs {tot_pairs}, stationary {tot_stat}")
