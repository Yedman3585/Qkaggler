"""Step 1 of the loader-core audit: look at the DATA of the ANGLE_k heads.

The ANGLE_k family loads `angle_words` (1219 rows x 75 Givens angles, brot bits
each) in J-word batches: batch k holds columns [J*k, J*k+J), so circuit k has to
turn batch k-1 into batch k for the address the state preparations selected.

This script never touches the circuits or the cost model.  It measures the bit
matrices themselves:

* density of ones;
* GF(2) rank of the batch matrix and of the delta to the previous batch;
* repeated rows and columns;
* how much of each output bit is an AFFINE function of the address bits (that
  part is free: CNOTs), and what is left over;
* the same numbers for a uniform random matrix of the same shape, as control.

    python head_probe.py SUBMISSION.npz [--J 5] [--brot 7]
"""
from __future__ import annotations

import argparse

import numpy as np


def gf2_rank(mat: np.ndarray) -> int:
    """Rank over GF(2) of a 0/1 matrix, by packed Gaussian elimination."""
    rows = [int(''.join('1' if v else '0' for v in r), 2) for r in mat.astype(np.uint8)]
    rank = 0
    for col in range(mat.shape[1] - 1, -1, -1):
        bit = 1 << col
        pivot = None
        for i, r in enumerate(rows):
            if r & bit:
                pivot = i
                break
        if pivot is None:
            continue
        p = rows.pop(pivot)
        rows = [r ^ p if (r & bit) else r for r in rows]
        rank += 1
    return rank


def gf2_solve_affine(A: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    """Least-residual affine fit y ~ A x over GF(2) (exact if consistent).

    Returns (residual vector, residual weight).  A is (n, m) with a constant
    column appended by the caller.
    """
    n, m = A.shape
    M = np.concatenate([A, y.reshape(-1, 1)], axis=1).astype(np.uint8) % 2
    # forward elimination over columns of A
    piv_rows: list[int] = []
    piv_cols: list[int] = []
    r = 0
    for c in range(m):
        sel = None
        for i in range(r, n):
            if M[i, c]:
                sel = i
                break
        if sel is None:
            continue
        M[[r, sel]] = M[[sel, r]]
        rows = np.nonzero(M[:, c])[0]
        for i in rows:
            if i != r:
                M[i] ^= M[r]
        piv_rows.append(r)
        piv_cols.append(c)
        r += 1
        if r == n:
            break
    # back-substitute a particular solution
    x = np.zeros(m, dtype=np.uint8)
    for rr, cc in zip(piv_rows, piv_cols):
        x[cc] = M[rr, m]
    resid = (A.astype(np.uint8) @ x) % 2 ^ y.astype(np.uint8)
    return resid, int(resid.sum())


def bits_of(words: np.ndarray, brot: int) -> np.ndarray:
    """(n, J) words -> (n, J*brot) bits, little-endian within a word."""
    n, j = words.shape
    out = np.zeros((n, j * brot), dtype=np.uint8)
    for c in range(j):
        for b in range(brot):
            out[:, c * brot + b] = (words[:, c] >> b) & 1
    return out


def address_matrix(n: int, extra: tuple[int, int] | None) -> np.ndarray:
    """Binary address bits for n rows, plus a constant column.

    `extra` gives a structured (rank, bases) split so the rank/basis index bits
    are offered to the affine fit as well as the flat index bits.
    """
    width = max(1, int(np.ceil(np.log2(n))))
    cols = [((np.arange(n) >> b) & 1).astype(np.uint8) for b in range(width)]
    if extra is not None:
        R, B = extra
        idx = np.arange(n)
        lo = np.minimum(idx, R * B - 1)
        rank_i, basis_i = lo // B, lo % B
        for b in range(int(np.ceil(np.log2(R)))):
            cols.append(((rank_i >> b) & 1).astype(np.uint8))
        for b in range(int(np.ceil(np.log2(B)))):
            cols.append(((basis_i >> b) & 1).astype(np.uint8))
        cols.append((idx >= R * B).astype(np.uint8))
    cols.append(np.ones(n, dtype=np.uint8))
    return np.stack(cols, axis=1)


def report(name: str, Y: np.ndarray, A: np.ndarray, rng: np.random.Generator) -> dict:
    n, w = Y.shape
    dens = Y.mean()
    rank = gf2_rank(Y)
    urows = len({r.tobytes() for r in Y})
    ucols = len({Y[:, c].tobytes() for c in range(w)})
    resid_tot = 0
    for c in range(w):
        _, rw = gf2_solve_affine(A, Y[:, c])
        resid_tot += rw
    Yr = rng.integers(0, 2, size=(n, w), dtype=np.uint8)
    rank_r = gf2_rank(Yr)
    urows_r = len({r.tobytes() for r in Yr})
    resid_r = 0
    for c in range(w):
        _, rw = gf2_solve_affine(A, Yr[:, c])
        resid_r += rw
    print(f"{name:14s} dens={dens:.4f} rank={rank:3d}/{min(n,w):3d} "
          f"uniq_rows={urows:5d}/{n} uniq_cols={ucols:3d}/{w} "
          f"affine_resid={resid_tot:6d}/{n*w} ({resid_tot/(n*w):.4f})   "
          f"| random: rank={rank_r:3d} uniq_rows={urows_r:5d} "
          f"resid={resid_r/(n*w):.4f}")
    return {"density": dens, "rank": rank, "resid": resid_tot / (n * w)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--J", type=int, default=5)
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--heads", type=str, default="0,1,5,7,11")
    a = ap.parse_args()

    d = np.load(a.npz)
    aw = d["angle_words"]
    n, ncol = aw.shape
    print(f"angle_words {aw.shape}, values 0..{aw.max()}, brot={a.brot}, J={a.J}")
    A = address_matrix(n, (9, 127))
    print(f"address matrix: {A.shape} (flat bits + rank/basis bits + tail flag + const)")
    print()
    rng = np.random.default_rng(0)

    heads = [int(x) for x in a.heads.split(",")]
    print("== batch matrices (what the circuit must hold after it runs)")
    for k in heads:
        cols = slice(a.J * k, a.J * k + a.J)
        Y = bits_of(aw[:, cols], a.brot)
        report(f"batch k={k}", Y, A, rng)
    print()
    print("== delta to the previous batch (what the circuit must XOR in)")
    for k in heads:
        if k == 0:
            continue
        cur = bits_of(aw[:, a.J * k:a.J * k + a.J], a.brot)
        prev = bits_of(aw[:, a.J * (k - 1):a.J
                          * (k - 1) + a.J], a.brot)
        report(f"delta k={k}", cur ^ prev, A, rng)


if __name__ == "__main__":
    main()
