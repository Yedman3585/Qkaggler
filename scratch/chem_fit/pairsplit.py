"""Which groups carry inter-site pair content; how much of T's inter-site pair mass lies inside local sets."""
import sys, numpy as np
from target import load
from fitlib import SITES
z = load(); T = z['Tw']; ii, jj, sm = z['i'], z['j'], z['sm']
site = np.full(76, -1)
for s, o in enumerate(SITES):
    site[o] = s
inter = site[ii] != site[jj]
f = np.load(sys.argv[1]); U, W = f['U'], f['W']
u = U / np.linalg.norm(U, axis=2, keepdims=True)
ph = u[:, :, ii] * u[:, :, jj] * sm
A = np.einsum('rbc,rbp->rcp', W, ph)
H = A.reshape(-1, A.shape[-1]).T @ A.reshape(-1, A.shape[-1]) - T
for r in range(A.shape[0]):
    Ar = A[r]
    print(f'group {r}: inter-site share of |A_r|^2 {np.sum(Ar[:, inter]**2)/np.sum(Ar**2):.4f}  |A_r inter| {np.linalg.norm(Ar[:, inter]):.3f}')
# T mass per inter-site pair (row norm^2) and residual per pair
tm = np.sum(T ** 2, axis=1); hm = np.sum(H ** 2, axis=1)
od = np.where(inter)[0]
o = np.argsort(tm[od])[::-1]
print('T inter-site pair mass: top-100 share', tm[od][o[:100]].sum() / tm[od].sum(), ' top-400', tm[od][o[:400]].sum() / tm[od].sum())
# pairs by metal-ligand class
metal = set(sum(SITES[:8], []))
cls = np.array(['MM' if (a in metal and b in metal) else 'ML' if (a in metal or b in metal) else 'LL' for a, b in zip(ii, jj)])
for c in ('MM', 'ML', 'LL'):
    m = inter & (cls == c)
    print(f'{c}: pairs {m.sum():4d}  T mass {tm[m].sum():.4f}  residual mass {hm[m].sum():.3e} ({hm[m].sum()/hm.sum():.3f} of all)')
# ML pairs: same metal vs different metal blocks (T and residual), and the pp x ML coupling by metal
msite = np.full(76, -1)
for s, o in enumerate(SITES[:8]):
    msite[o] = s
ml = np.where(inter & (cls == 'ML'))[0]
mm_of = np.array([msite[ii[k]] if msite[ii[k]] >= 0 else msite[jj[k]] for k in ml])
same = mm_of[:, None] == mm_of[None, :]
Tb = T[np.ix_(ml, ml)]; Hb = H[np.ix_(ml, ml)]
print('ML x ML: T same-metal', np.sum(Tb[same]**2), ' cross-metal', np.sum(Tb[~same]**2),
      ' | residual same', np.sum(Hb[same]**2), ' cross', np.sum(Hb[~same]**2), ' total |H|^2', np.sum(H**2))
# ML pairs through a ligand shared by two metals
lig_of = np.array([jj[k] if msite[ii[k]] >= 0 else ii[k] for k in ml])
sharedlig = lig_of[:, None] == lig_of[None, :]
print('  cross-metal & same ligand: T', np.sum(Tb[~same & sharedlig]**2), ' residual', np.sum(Hb[~same & sharedlig]**2))
