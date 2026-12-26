"""A loader compiler for one ANGLE_k map, to price the head k1 against 204 ANDs.

The verifier resets the state between circuits, so circuit k is an independent
reversible map  (a, W_{k-1}(a), 0) -> (a, W_k(a), 0)  on the 1219 addresses.
Toffoli is the only charged gate: CX / CZ / X / SWAP / HMR are free, so the
circuit may use any XOR-combination of live wires as a control, and the cost is
exactly the number of ANDs.

The construction read off the cheap public circuit k2 (81 intermediates, then
123 products of pairs written into the word bits) is reproduced here as:

  * build a decoder tree of MASKS over the address bits -- a mask of support
    1219/2**t costs t-1 ANDs inside a shared tree;
  * for each (mask, output bit), fit a vector y in the span of the live wires
    that agrees with the output's residual on the mask's support, and emit one
    AND  p = mask * y, XORed into that output bit.

The fit needs span dimension >= |support|, which is what makes the schedule
graded: wide masks only become usable once enough products exist.

    python ldc.py SUBMISSION.npz --k 1 [--t 3] [--max-ands 400]
"""
from __future__ import annotations

import argparse

import numpy as np


def bits_of(words: np.ndarray, brot: int) -> np.ndarray:
    n, j = words.shape
    out = np.zeros((n, j * brot), dtype=np.uint8)
    for c in range(j):
        for b in range(brot):
            out[:, c * brot + b] = (words[:, c] >> b) & 1
    return out


def solve_on_support(wires: np.ndarray, support: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
    """Coefficients c with (c @ wires)[support] == rhs[support], or None."""
    A = wires[:, support].T.copy() % 2          # |S| x nwires
    b = rhs[support].copy() % 2
    rows, cols = A.shape
    piv: list[tuple[int, int]] = []
    r = 0
    for c in range(cols):
        sel = None
        for i in range(r, rows):
            if A[i, c]:
                sel = i
                break
        if sel is None:
            continue
        if sel != r:
            A[[r, sel]] = A[[sel, r]]
            b[[r, sel]] = b[[sel, r]]
        hit = np.nonzero(A[r + 1:, c])[0] + r + 1
        if hit.size:
            A[hit] ^= A[r]
            b[hit] ^= b[r]
        piv.append((r, c))
        r += 1
        if r == rows:
            break
    if np.any(b[r:]):
        return None                              # inconsistent
    x = np.zeros(cols, dtype=np.uint8)
    for rr, cc in reversed(piv):
        x[cc] = b[rr] ^ (A[rr] @ x % 2) ^ (A[rr, cc] * x[cc] % 2)
    return x


def compile_map(addr: np.ndarray, win: np.ndarray, target: np.ndarray,
                t_start: int, max_ands: int, verbose: bool = True) -> tuple[int, int]:
    """Return (ANDs used, residual point count) for one ANGLE_k map."""
    L = addr.shape[1]
    wires = [np.ones(L, dtype=np.uint8)]                     # constant
    wires += [addr[i].copy() for i in range(addr.shape[0])]  # address bits
    wires += [win[i].copy() for i in range(win.shape[0])]    # incoming word bits
    n_in = len(wires)
    ands = 0

    # Lazily built decoder tree of masks: node (d, code) = AND of d address
    # half-spaces.  A node of depth d costs one AND on top of its parent, so a
    # fresh depth-d mask costs d-1 and every prefix stays available for reuse.
    tree: dict[tuple[int, int], np.ndarray] = {}

    def mask(d: int, code: int) -> tuple[np.ndarray, int]:
        """Return (mask vector, ANDs newly spent) for node (d, code)."""
        if (d, code) in tree:
            return tree[(d, code)], 0
        bit = addr[d - 1] if (code >> (d - 1)) & 1 else addr[d - 1] ^ 1
        if d == 1:
            v, spent = bit.copy(), 0                      # a bare half-space is free
        else:
            parent, spent = mask(d - 1, code & ((1 << (d - 1)) - 1))
            v = parent & bit
            spent += 1
        tree[(d, code)] = v
        if d > 1:
            wires.append(v)
        return v, spent

    resid = target.copy()
    depth_max = min(8, addr.shape[0])
    stuck = 0
    while resid.any() and ands < max_ands:
        progressed = False
        for j in range(resid.shape[0]):
            if not resid[j].any() or ands >= max_ands:
                continue
            budget = len(wires) - 4                       # need |support| <= dim
            best = None
            for d in range(1, depth_max + 1):
                for code in range(1 << d):
                    key = (d, code)
                    v = tree.get(key)
                    if v is None:
                        # cost of creating it: count the missing ancestors
                        miss = sum(1 for dd in range(2, d + 1)
                                   if (dd, code & ((1 << dd) - 1)) not in tree)
                        if miss > 6:
                            continue
                        v = np.ones(L, dtype=np.uint8)
                        for b in range(d):
                            v = v & (addr[b] if (code >> b) & 1 else addr[b] ^ 1)
                    s = int(v.sum())
                    if s == 0 or s > budget:
                        continue
                    if not (v & resid[j]).any():
                        continue
                    best = (s, d, code)
                    break
                if best is not None:
                    break
            if best is None:
                continue
            _, d, code = best
            m, spent = mask(d, code)
            ands += spent
            W = np.stack(wires)
            support = np.nonzero(m)[0]
            c = solve_on_support(W, support, resid[j])
            if c is None:
                continue
            y = (c @ W) % 2
            p = (m & y).astype(np.uint8)
            if not p.any():
                continue
            resid[j] ^= p
            wires.append(p)
            ands += 1
            progressed = True
        if not progressed:
            stuck += 1
            if stuck > 2:
                break
        if verbose and ands % 40 < 2:
            print(f"    ands={ands:4d} dim={len(wires):4d} residual={int(resid.sum()):6d}")
    if verbose:
        print(f"  inputs {n_in} wires, tree nodes {len(tree)}")
    return ands, int(resid.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--t", type=int, default=3)
    ap.add_argument("--max-ands", type=int, default=400)
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--J", type=int, default=5)
    a = ap.parse_args()

    aw = np.load(a.npz)["angle_words"]
    L = aw.shape[0]
    J, brot = a.J, a.brot
    cur = bits_of(aw[:, J * a.k:J * a.k + J], brot)
    prev = (bits_of(aw[:, J * (a.k - 1):J * (a.k - 1) + J], brot) if a.k
            else np.zeros_like(cur))
    delta = cur ^ prev
    keep = [c for c in range(J * brot) if c % brot != brot - 1]   # bit6 == bit5 in the delta
    target = delta[:, keep].T.copy()
    addr = np.stack([((np.arange(L) >> b) & 1).astype(np.uint8)
                     for b in range((L - 1).bit_length())])
    print(f"ANGLE_{a.k}: {L} addresses, {target.shape[0]} independent outputs, "
          f"{addr.shape[0]} address bits, t={a.t}")
    ands, left = compile_map(addr, prev.T.copy(), target, a.t, a.max_ands)
    print(f"RESULT k={a.k}: {ands} ANDs, residual {left} wrong bits "
          f"(public: {'243' if a.k == 0 else '238'} for a head, 198-204 cheap)")


if __name__ == "__main__":
    main()
