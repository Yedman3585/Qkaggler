"""Exact discrete descent on two-body Givens words (error_2), with optional pair moves.

Moves change one word of one vector by a step (default +-1).  Candidates are ranked with an expansion of the
error change around the current vector u (exact up to the quartic self term T(d,d,d,d), d = u' - u), and the
best ones are checked exactly (one T matvec) before one is applied.  Several moves per vector visit, a w refit
(L-BFGS, warm start) after each sweep.  With --pairs K, a vector where no single move helps also tries every
pair of its K most promising single moves (two words at once).  Incremental errors match a fresh recomputation
to 1e-12.  Results: experiments/results/2026-12-10-chem-own-quantization-pipeline-DO-NOT-REPEAT.md (after
staged quantization the words are a local optimum: a sweep gains about 0.01-0.02 mHa, pairs gain nothing).

    PYTHONPATH=kickmix:verifiers DFTHC_DATA=. python tools/chemquant/descent.py START.npz EDGES.npz OUT.npz         [--sweeps 20] [--moves 4] [--refit 300] [--steps -1 1] [--pairs 16]

START.npz: a continuous structure (U, W) or words (words, w), e.g. optimizer/quantize.py output.
EDGES.npz: any npz with `tree_edges` (the Givens tree the words live in).
The target's one-body shift S is the verifier's fixed shift (optimizer/paths.SHIFTS), as polish_words.polish uses.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'optimizer'))
sys.path.insert(0, str(ROOT / 'verifiers'))
from paths import SHIFTS  # noqa: E402  (puts the verifiers on sys.path)
from polish_words import Polisher, refit_w  # noqa: E402
from encode import tree_angles, to_words  # noqa: E402
from dfthcsos.verify import native_inputs  # noqa: E402
from dfthcsos.scoreinfra.reference import check_fcidump, load_reference  # noqa: E402

N, BROT = 76, 7


class Descent(Polisher):
    def __init__(self, words, w, T, edges, steps):
        super().__init__(words, w, T, edges, steps, BROT)
        self.lo, self.hi = -10 ** 9, 10 ** 9           # no gauge window: any word mod 2^BROT
        self.T4 = T.reshape(N, N, N, N)
        self.groups = np.arange(self.R * self.B) // self.B
        self.exact_checks = self.rejects = self.pair_moves = 0
        self.pairs = 0
        self._gb_for = -1

    def set_weights(self, w):
        super().set_weights(w)
        P = np.einsum('mp,mq->mpq', self.u, self.u).reshape(self.R * self.B, -1)
        self.TP = self.T @ P.T                            # (N^2, RB), kept current

    def visit(self, b, max_moves):
        moved = 0
        for _ in range(max_moves):
            if not self.move_once(b):
                break
            moved += 1
        return moved

    def gains(self, b, cands):
        """Expansion of the error change for candidate rows `cands` of vector b: (un, gain, dF)."""
        B = self.B; r = b // B; s = slice(r * B, (r + 1) * B); j = b - r * B
        u = self.u[b]
        un = self.decode(np.asarray(cands))               # (n, N)
        d = un - u
        # F part (exact): delta = new K row - old
        delta = (un @ self.u.T) ** 2 - self.K[b]; delta[:, b] = 0.0
        Mb = self.M[b]
        wr = self.w[r]                                    # (B, C); M block r = wr wr^T
        dr = delta[:, s] @ wr                             # delta^T M delta = ||wr^T delta_r||^2 (M block-diagonal)
        dMd = np.einsum('nc,nc->n', dr, dr)
        dF = 4 * delta @ self.G[:, b] + 2 * (Mb[b] * dMd + (delta[:, s] @ Mb[s]) ** 2)
        # L part: cross terms exact through Z, self term by expansion (no quartic)
        off = np.ones(B, bool); off[j] = False
        Z = (self.TP[:, s][:, off] @ Mb[s][off]).reshape(N, N)
        cross = np.einsum('np,pq,nq->n', un, Z, un) - u @ Z @ u
        Y = self.TP[:, b].reshape(N, N)
        if self._gb_for != b:
            self._Gb = (u @ self.T4.reshape(N, -1)).reshape(N, N, N)   # G[q,r,s] = sum_p T_pqrs u_p
            self._gb_for = b
        Gb = self._Gb
        H = Gb @ u                                         # H[q,r] = sum_s G[q,r,s] u_s
        lin = 4 * d @ (Y @ u)
        quad = 2 * np.einsum('np,pq,nq->n', d, Y, d) + 4 * np.einsum('np,pq,nq->n', d, H, d)
        cub = np.empty(len(d))
        for c0 in range(0, len(d), 256):                   # chunked: (n, N^2) would be large for pair lists
            dd = np.einsum('np,nq->npq', d[c0:c0 + 256], d[c0:c0 + 256]).reshape(-1, N * N)
            cub[c0:c0 + 256] = 4 * np.einsum('nq,nq->n', d[c0:c0 + 256], dd @ Gb.reshape(N, -1).T)
        dself = lin + quad + cub
        dL = 2 * cross + Mb[b] * dself
        return un, dF - 2 * dL, dF

    def try_apply(self, b, un, dF, moves, gain):
        """Exact check of the best candidates (by `gain`); apply the first that lowers the error."""
        B = self.B; r = b // B; s = slice(r * B, (r + 1) * B); j = b - r * B
        Mb = self.M[b]
        off = np.ones(B, bool); off[j] = False
        for i in np.argsort(gain)[:4]:
            if gain[i] >= -1e-15:
                return False
            self.exact_checks += 1
            Pn = np.outer(un[i], un[i]).ravel()
            tp = self.T @ Pn
            Pg = np.einsum('mp,mq->mpq', self.u[s], self.u[s]).reshape(B, -1)
            qn = Pg @ tp; qnn = Pn @ tp
            dLx = 2 * (qn[off] - self.Q[b, s][off]) @ Mb[s][off] + Mb[b] * (qnn - self.Q[b, b])
            gx = dF[i] - 2 * dLx
            if gx < -1e-15:
                mv = moves[i]
                for t, st in mv[1:]:
                    self.k[b, t] += st
                self.apply(b, mv[0][0], mv[0][1], un[i], qn, qnn)
                self.TP[:, b] = tp
                self._gb_for = -1
                return len(mv)
            self.rejects += 1
        return False

    def move_once(self, b):
        cands, moves = [], []
        for t in range(self.k.shape[1]):
            for st in self.steps:
                row = self.k[b].copy(); row[t] += st; cands.append(row); moves.append(((t, st),))
        un, gain, dF = self.gains(b, cands)
        got = self.try_apply(b, un, dF, moves, gain)
        if got or not self.pairs:
            return got
        # no single move helps: pairs of the `pairs` most promising single moves (different angles)
        top = np.argsort(gain)[:self.pairs]
        pc, pm = [], []
        for x in range(len(top)):
            for y in range(x + 1, len(top)):
                (t1, s1), = moves[top[x]]; (t2, s2), = moves[top[y]]
                if t1 == t2:
                    continue
                row = self.k[b].copy(); row[t1] += s1; row[t2] += s2
                pc.append(row); pm.append(((t1, s1), (t2, s2)))
        un, gain, dF = self.gains(b, pc)
        got = self.try_apply(b, un, dF, pm, gain)
        if got:
            self.pair_moves += 1
        return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start'); ap.add_argument('edges'); ap.add_argument('out')
    ap.add_argument('--sweeps', type=int, default=20); ap.add_argument('--moves', type=int, default=4)
    ap.add_argument('--refit', type=int, default=300); ap.add_argument('--steps', type=int, nargs='+', default=[-1, 1])
    ap.add_argument('--pairs', type=int, default=0, help='if no single move helps, try pairs of the K best singles')
    a = ap.parse_args()
    log = lambda *x: print(*x, flush=True)
    edges = np.load(a.edges)['tree_edges']
    z = np.load(a.start)
    if 'words' in z.files:
        words, w = z['words'], np.asarray(z['w'], np.float64)
    else:
        words = to_words(tree_angles(z['U'].reshape(-1, N), edges), BROT)
        w = np.asarray(z['W'], np.float64)
    with np.load(SHIFTS) as zs:                   # the verifier's fixed shift (submitted shifts are ignored)
        S = native_inputs({'U': np.zeros((1, 1, N)), 'W': w, 'H2_I': w.sum(axis=1), 'H1_I': zs['H1_I'],
                           'Hsym_lower': zs['Hsym_lower']})[2]
    ref = load_reference(check_fcidump())
    T = np.asarray(ref['tei'], np.float64).reshape(N * N, N * N).copy()
    eye = np.eye(N).ravel()
    T += 0.5 * (np.outer(S.ravel(), eye) + np.outer(eye, S.ravel()))
    t0 = time.time()
    p = Descent(words, w, T, edges, tuple(a.steps))
    p.pairs = a.pairs
    log(f'start: error_2 {1e3 * np.sqrt(p.error2()):.4f} mHa  shape {w.shape}  ({time.time() - t0:.0f} s)')
    p.set_weights(refit_w(p, a.refit))
    log(f'w refit: error_2 {1e3 * np.sqrt(p.error2()):.4f} mHa  ({time.time() - t0:.0f} s)')
    for sw in range(a.sweeps):
        ts, moved = time.time(), 0
        for b in np.random.default_rng(sw).permutation(p.R * p.B):
            moved += p.visit(int(b), a.moves)
        e_mv = np.sqrt(p.error2())
        p.set_weights(refit_w(p, a.refit))
        log(f'sweep {sw}: {moved} moves ({p.pair_moves} pairs, {p.exact_checks} checks, {p.rejects} rejected), error_2 {1e3 * e_mv:.4f} -> '
            f'{1e3 * np.sqrt(p.error2()):.4f} mHa after refit  ({time.time() - ts:.0f} s)')
        np.savez(a.out, words=p.k % (1 << BROT), w=p.w, tree_edges=edges)
        if moved == 0:
            break


if __name__ == '__main__':
    main()
