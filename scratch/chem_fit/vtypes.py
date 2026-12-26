"""Vector-type statistics: localization (PR), top-1/top-2 weight, two-site 'bond' vectors."""
import sys, numpy as np
SITES = [[2,3,4,5,6],[16,17,18,19,20],[21,22,23,24,25],[26,27,28,29,30],[44,45,46,47,48],[49,50,51,52,53],
         [54,55,56,57,58],[68,69,70,71,72],[7,12,14],[8,13,15],[9,10,11],[31,32,34],[33,39,40],[41,42,43],
         [59,60,63],[61,62,66],[64,65,67],[35,36,37,38],[0,1],[73,74,75]]
site = np.full(76, -1)
for s, o in enumerate(SITES): site[o] = s
def stats(u, w, tag):
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    p = u ** 2
    pr = 1 / np.sum(p ** 2, -1)
    ps = np.zeros((p.shape[0], len(SITES)))
    for s in range(len(SITES)): ps[:, s] = p[:, site == s].sum(1)
    top = np.sort(ps, 1)[:, ::-1]
    one = top[:, 0] > 0.9; two = (~one) & (top[:, 0] + top[:, 1] > 0.9)
    print(f'{tag}: n {len(u)}  PR mean {pr.mean():.2f} med {np.median(pr):.2f}  one-site {one.mean():.2f}  two-site {two.mean():.2f}  '
          f'multi {1-one.mean()-two.mean():.2f}  site-PR {np.mean(1/np.sum(ps**2,1)):.2f}')
    if w is not None:
        print('   copies with all w same sign:', np.mean([np.all(w[r,:,c] >= 0) or np.all(w[r,:,c] <= 0) for r in range(w.shape[0]) for c in range(w.shape[2])]))
z = np.load(sys.argv[1], allow_pickle=False)
if 'U' in z.files and z['U'].ndim == 3:
    stats(z['U'].reshape(-1, 76), z['W'], sys.argv[1].split('/')[-1])
else:
    print(z.files)
    U = z['U']; w = z['w'] if 'w' in z.files else None
    R, B, C = w.shape
    stats(U[76:], w, 'public')
