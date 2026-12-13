import sys, numpy as np
from als import ALS, sign_gauge
z = np.load(sys.argv[1]); U, W = z['U'], z['W']
als = ALS()
D = lambda W: 0.5 * np.sum(np.sum(np.abs(W), 1) ** 2 - np.sum(W, 1) ** 2)
print('before: error', 1e3 * als.error(U, W), 'D', D(W))
W2 = sign_gauge(W, iters=400)
print('after gauge rotation: error', 1e3 * als.error(U, W2), 'D', D(W2))
