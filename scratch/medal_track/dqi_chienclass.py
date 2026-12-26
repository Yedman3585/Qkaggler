"""Classify failing DQI shots: does the Chien search find the true error positions? (scratch, 25.12)

usage: python dqi_chienclass.py truepos.txt ccz_<idx>.tsv ...
truepos.txt: output of `dqi_euclid ... --idx file` (lines "idx kK ...", then "   pos/val: p/v ...").
ccz_<idx>.tsv: written by `dqisim_dbg one` (op, a, b, c, va, vb, vc, active) for every CCZ.
The Chien CCZs are those with q590 as third control, one per position in position order.
"""
import csv
import re
import sys


def read_true(path):
    true = {}
    lines = open(path).read().split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^(\d+) k(\d+)", line)
        if m and i + 1 < len(lines) and "pos/val:" in lines[i + 1]:
            true[int(m.group(1))] = dict(tuple(map(int, x.split("/"))) for x in lines[i + 1].split(":")[1].split())
    return true


def main():
    true = read_true(sys.argv[1])
    for path in sys.argv[2:]:
        idx = int(re.search(r"ccz_(\d+)\.tsv", path).group(1))
        rows = [r for r in csv.reader(open(path), delimiter="\t") if r[3] == "590"][:4095]
        act = [r[7] == "1" for r in rows]
        hit = [r[4] == "1" and r[5] == "1" and r[7] == "1" for r in rows]
        tp = true.get(idx, {})
        found = sum(hit[p] for p in tp)
        active = sum(act[p] for p in tp)
        spurious = sum(hit) - found
        verdict = "no truth" if not tp else ("LAMBDA RIGHT" if found == active and spurious == 0 else "LAMBDA WRONG")
        print(f"{idx} k {len(tp)} active_true {active} found {found} spurious {spurious} "
              f"inactive_true {[p for p in tp if not act[p]]} -> {verdict}")


if __name__ == "__main__":
    main()
