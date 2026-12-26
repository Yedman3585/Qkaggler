"""Block structure of the 7-bit rounding damage: which pair blocks (pp x pp, pp x pq, pq x pq) carry dH = H_round - H_cont."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chem_fit'))
from target import load
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']; P = T.shape[0]
s = np.load(sys.argv[1]); W = np.asarray(s['W'], np.float64); edges = s['edges']; th = np.asarray(s['theta'], np.float64)
R, B, C = W.shape; N = 76
def decode(t):
    a = np.pi * t; v = np.zeros((t.shape[0], N)); v[:, 0] = 1
    co, si = np.cos(a), np.sin(a)
    for k, (p, c) in enumerate(edges):
        pv, cv = v[:, p].copy(), v[:, c].copy()
        v[:, p] = co[:, k] * pv - si[:, k] * cv; v[:, c] = si[:, k] * pv + co[:, k] * cv
    return v
def resid(u):
    ph = (u[:, ii] * u[:, jj] * sm).reshape(R, B, P)
    A = np.einsum('rbc,rbp->rcp', W, ph).reshape(-1, P)
    return A.T @ A - T, A
Hc, Ac = resid(decode(th)); Hq, Aq = resid(decode(np.rint(th * 64) / 64))
dH = Hq - Hc
d = ii == jj; o = ~d
def blk(M):
    return {k: np.linalg.norm(M[np.ix_(a, b)]) * (np.sqrt(2) if k == 'pp x pq' else 1) * 1e3
            for k, (a, b) in {'pp x pp': (d, d), 'pp x pq': (d, o), 'pq x pq': (o, o)}.items()}
print('|H_cont| %.2f  |H_round| %.2f  |dH| %.2f mHa' % (1e3*np.linalg.norm(Hc), 1e3*np.linalg.norm(Hq), 1e3*np.linalg.norm(dH)))
for name, M in (('H_cont', Hc), ('dH', dH), ('T', T)):
    print(name, {k: round(v, 2) for k, v in blk(M).items()})
# share of dA (feature error) on diagonal pairs
dA = Aq - Ac
print('|dA| diag %.4f offdiag %.4f   |A| diag %.3f offdiag %.3f' % (np.linalg.norm(dA[:, d]), np.linalg.norm(dA[:, o]), np.linalg.norm(Ac[:, d]), np.linalg.norm(Ac[:, o])))
