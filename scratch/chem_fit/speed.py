import time, sys
import numpy as np, jax, jax.numpy as jnp
dt = sys.argv[1] if len(sys.argv) > 1 else 'f32'
if dt == 'f64':
    jax.config.update('jax_enable_x64', True)
from fitlib import Problem, make_loss
dev = jax.devices('cpu')[0] if 'cpu' in sys.argv else jax.devices()[0]
print(dev)
prob = Problem(jnp.float64 if dt == 'f64' else jnp.float32, dev)
R, B, C = 9, 127, 45
rng = np.random.default_rng(0)
U = jax.device_put(jnp.asarray(rng.normal(size=(R, B, 76)), prob.dtype), dev)
w = jax.device_put(jnp.asarray(0.01 * rng.normal(size=(R, B, C)), prob.dtype), dev)
f = jax.jit(jax.value_and_grad(make_loss(prob, 1e-4)))
v, g = f((U, w)); v.block_until_ready()
t = time.time()
for _ in range(20):
    v, g = f((U, w))
v.block_until_ready()
print(dt, 'sec/eval', (time.time() - t) / 20)
