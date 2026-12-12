#!/bin/bash
set -e
W=~/inv35
SRC0=/mnt/c/Users/user/Desktop/quantum_kaggle/syed_portfolio/thembones/invsqrt/src_dq18c
CFG0=/mnt/c/Users/user/Desktop/quantum_kaggle/syed_portfolio/thembones/invsqrt/cfg/cfg_dq18c.json
mkdir -p $W/wd $W/out
rm -rf $W/src && cp -r $SRC0 $W/src && rm -rf $W/src/__pycache__
~/venv-jax/bin/python -I - "$W" "$CFG0" <<'PY'
import json, os, sys
import numpy as np
W, cfg0 = sys.argv[1], sys.argv[2]
x = np.arange(1, 3133452 + 1, dtype=np.longdouble)
s = np.sqrt(x)
target = np.floor(np.longdouble(2) ** 64 / s + np.longdouble(0.5)).astype(np.uint64)
tol = (np.longdouble(2) ** 40 / s).astype(np.float64)
np.savez(os.path.join(W, 'wd', 'chain.npz'), target=target, tol=tol)
cfg = json.load(open(cfg0))
txt = json.dumps(cfg).replace('<HOME>/qcc/ws/f9_i1/src/dq18c', os.path.join(W, 'src'))
cfg = json.loads(txt)
cfg['_fc18m9'] = None
cfg['ep_prog_dir'] = os.path.join(W, 'src', 'fcsup')
left = [k for k, v in cfg.items() if '<HOME>' in json.dumps(v)]
json.dump(cfg, open(os.path.join(W, 'cfg_dq18c_local.json'), 'w'))
print('chain.npz written; target[0..2]', target[:3], 'tol[0]', tol[0], '; cfg keys still with <HOME>:', left)
PY
grep -h "^import\|^from" $W/src/invsqrt_fc_g8.py $W/src/invsqrt_fc_kit.py $W/src/invsqrt_fc_gen.py | sort -u | head -20
free -g | head -2
