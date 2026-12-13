import numpy as np, jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from fitlib import Problem, GramProblem, make_loss
z = np.load('runs/fit_rr_eig_b.npz')
cpu = jax.devices('cpu')[0]
p64 = Problem(jnp.float64, cpu)
ref = jax.jit(jax.grad(make_loss(p64, 1e-5)))((jnp.asarray(z['U'], jnp.float64), jnp.asarray(z['W'], jnp.float64)))
res = {}
for name, P in [('full32', Problem(jnp.float32)), ('gram32', GramProblem(jnp.float32))]:
    pa = (jnp.asarray(z['U'], jnp.float32), jnp.asarray(z['W'], jnp.float32))
    g = jax.jit(jax.grad(make_loss(P, 1e-5)))(pa)
    for k, (x, y) in enumerate(zip(g, ref)):
        x = np.asarray(x, np.float64).ravel(); y = np.asarray(y).ravel()
        print(name, ['U', 'W'][k], 'rel err vs f64', np.linalg.norm(x - y) / np.linalg.norm(y))
