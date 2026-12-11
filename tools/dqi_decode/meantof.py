"""Mean Toffoli count per segment from a dqitrace snapshot file (the tracer stores the running Toffoli sum over all
shots after each snapshot).

usage: python meantof.py PREFIX
"""
import sys
import numpy as np


def main():
    pre = sys.argv[1]
    with open(pre + '_snaps.bin', 'rb') as f:
        nq = int(np.frombuffer(f.read(4), np.uint32)[0])
        data = f.read()
    # infer W from the record size: 8 (idx) + nq*W*8 + W*8 + 8
    for W in (16, 32, 64, 128):
        rec = 8 + nq * W * 8 + W * 8 + 8
        if len(data) % rec == 0:
            break
    nshots = 64 * W
    rows = []
    for k in range(len(data) // rec):
        r = data[k * rec:(k + 1) * rec]
        idx = int(np.frombuffer(r[:8], np.uint64)[0]); ts = int(np.frombuffer(r[-8:], np.uint64)[0])
        rows.append((idx, ts / nshots))
    prev = None
    for idx, t in rows:
        if prev is not None:
            print(f'{prev[0]:>10}-{idx:<10} {t - prev[1]:10.1f}')
        prev = (idx, t)
    print('W', W, 'shots', nshots, 'last cumulative', rows[-1][1])


if __name__ == '__main__':
    main()
