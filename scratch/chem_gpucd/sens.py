"""Where does 7-bit rounding hurt?  Round one group at a time (w fixed) and report error_2; also the pp x pp
(Coulomb) block of T' and the best rank-C fit of it by diagonal X (standard-basis vectors, exact on the lattice)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chem_fit'))
from target import load
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']; P = T.shape[0]
s = np.load(sys.argv[1]); W = np.asarray(s['W'], np.float64); edges = s['edges']; th = np.asarray(s['theta'], np.float64)
R, B, C = W.shape; N = 76

def decode(t):  # t: theta/pi (n, 75)
    a = np.pi * t; v = np.zeros((t.shape[0], N)); v[:, 0] = 1
    co, si = np.cos(a), np.sin(a)
    for k, (p, c) in enumerate(edges):
        pv, cv = v[:, p].copy(), v[:, c].copy()
        v[:, p] = co[:, k] * pv - si[:, k] * cv; v[:, c] = si[:, k] * pv + co[:, k] * cv
    return v

def err(u):
    ph = (u[:, ii] * u[:, jj] * sm).reshape(R, B, P)
    A = np.einsum('rbc,rbp->rcp', W, ph).reshape(-1, P)
    H = A.T @ A - T
    return 1e3 * np.linalg.norm(H)

thq = np.rint(th * 64) / 64
u0 = decode(th); uq = decode(thq)
print(f'continuous {err(u0):.3f}  all rounded {err(uq):.3f}')
for g in range(R):
    u = u0.copy(); sl = slice(g * B, (g + 1) * B); u[sl] = uq[sl]
    print(f'  round only group {g}: {err(u):8.3f}')
# Coulomb block
dg = np.where(ii == jj)[0]
Jp = T[np.ix_(dg, dg)]
print(f'|T| {np.linalg.norm(T):.4f}  |pp x pp| {np.linalg.norm(Jp):.4f}  share {np.linalg.norm(Jp)**2/np.linalg.norm(T)**2:.4f}')
ev = np.sort(np.linalg.eigvalsh(Jp))[::-1]
for c in (20, 30, 40, 45, 50, 60, 76):
    tail = np.sum(ev[c:] ** 2) + np.sum(ev[ev < 0] ** 2) * (c >= 76)
    print(f'  diagonal group rank {c}: pp-block error {1e3*np.sqrt(np.sum(np.clip(ev[c:],0,None)**2)+np.sum(np.clip(ev,None,0)**2)):.3f} mHa')
