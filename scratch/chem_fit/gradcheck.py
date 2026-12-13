import time, numpy as np, jax, jax.numpy as jnp
from fitlib import Problem, GramProblem, make_loss
z = np.load('runs/fit_rr_eig_b.npz')
p1 = Problem(jnp.float32); p2 = GramProblem(jnp.float32)
pa = (jnp.asarray(z['U'], jnp.float32), jnp.asarray(z['W'], jnp.float32))
g1 = jax.jit(jax.grad(make_loss(p1, 1e-5))); g2 = jax.jit(jax.grad(make_loss(p2, 1e-5)))
a = g1(pa); b = g2(pa)
for x, y in zip(a, b):
    x = np.asarray(x).ravel(); y = np.asarray(y).ravel()
    print('cos', x @ y / np.linalg.norm(x) / np.linalg.norm(y), 'rel diff', np.linalg.norm(x - y) / np.linalg.norm(x))
for g in (g1, g2):
    r = g(pa); r[0].block_until_ready(); t = time.time()
    for _ in range(20): r = g(pa)
    r[0].block_until_ready(); print('sec/grad', (time.time() - t) / 20)
