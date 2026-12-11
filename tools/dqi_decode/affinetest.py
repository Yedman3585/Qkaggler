"""Fast GF(2)-affinity tests of many candidate bit columns against the qubits of one snapshot.

tester = AffineTester(Qb) with Qb shots x nq (uint8); tester(T) -> bool per column of T (shots x m, uint8):
True when the column is a GF(2)-affine function of the qubits on these shots.  Uses 64 random combinations of the
left null space of [Qb | 1], so a false positive has probability 2^-64.
"""
import numpy as np


class AffineTester:
    def __init__(self, Qb, nrand=64, seed=1):
        S, n = Qb.shape
        M = np.concatenate([Qb.astype(np.uint8), np.ones((S, 1), np.uint8), np.eye(S, dtype=np.uint8)], 1)
        P = np.packbits(M, axis=1, bitorder='little'); nb = P.shape[1]
        P = np.concatenate([P, np.zeros((S, (-nb) % 8), np.uint8)], 1).view(np.uint64).copy()
        def bit(rows, c): return (rows[:, c >> 6] >> np.uint64(c & 63)) & np.uint64(1)
        row = 0
        for c in range(n + 1):
            hits = np.flatnonzero(bit(P[row:], c))
            if not len(hits): continue
            r = row + hits[0]
            if r != row: P[[row, r]] = P[[r, row]]
            mask = bit(P, c).astype(bool); mask[row] = False
            P[mask] ^= P[row]
            row += 1
            if row == S: break
        self.rank = row
        Z = np.unpackbits(P[row:].view(np.uint8), axis=1, bitorder='little')[:, n + 1:n + 1 + S]
        rng = np.random.default_rng(seed)
        R = rng.integers(0, 2, (nrand, Z.shape[0]), dtype=np.uint8)
        self.Z = ((R.astype(np.float32) @ Z.astype(np.float32)) % 2).astype(np.float32)

    def __call__(self, T):
        out = self.Z @ T.astype(np.float32)
        return ~((out % 2).astype(bool).any(0))
