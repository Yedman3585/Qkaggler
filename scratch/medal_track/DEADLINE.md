# Deadline playbook (final two picks, 20 January 2027)

Run in the last 48 hours, and again after any public release.  Nothing goes to Kaggle without the user's consent;
the user uploads from the team account.

## 1. Board and releases

```
bash setE/refresh.sh                      # new LB snapshot in ~/lb_<stamp>/, diff, newest and best notebooks
```

* Blocks (many teams at one 5-decimal score) share one private draw when they ship the same bytes; find their zip
  members (`setE/zipmembers.py` on the notebook's `submission.zip`, `kaggle kernels output <ref> -p <new dir>`).
* Every download goes to its own new folder; run Python on it only with `-I` from our script folder.

## 2. Best member per track

* invsqrt: `invsim` on all x (`~/ds/medal/invm/invsim c.iops ~/ds/inv/ref.bin --threads 16`), then the official
  verifier on the chosen file.  Files with different bytes draw independent ±2e-7 noise; a gain below that changes
  only the tie order.
* DQI: the public file's own failure rate (dqisim on 1,024,000 seed-101 shots, `setA2_1225/long_*.sh`); cost from
  `dqisim --stats`.  A rehash (`tools/dqi_rehash.py`) gives an independent private draw.
* chemistry: `tools/chem_wfit.py check` (official formulas), then `dfthcsos/verify.py` on the full run dir.
  Margins below ~3e-13 Ha are not steerable (`setE/sq_ac97/README.md`).

## 3. The two picks

* D-type: best members, DQI rehashed (own draw).  X-type: exact bytes of the biggest block near the silver line
  plus our better chemistry, so it ranks on top of that block when the block's draw is clean (`setE/build_X2.py`).
* Inside a block the order is chemistry cost, then submission time.  If more than ~30 block members ship a better
  chemistry npz than ours, squeeze that npz a little further (`setE/sq_ac97/README.md`, decision paragraph).
* Monte Carlo on the final board: `setE/medal_mc.py LB.csv [--second]` and `setE/medal_mc_k.py` (X pick K deep in
  its block).  Pick the pair with the best silver probability.

## 4. Files

* zips in `quantum_kaggle/submissions/`, a CREDITS file next to each (Apache-2.0 NOTICE of every public source).
* Record the final pair, hashes and MC numbers in `README.md` here and in memory `medal-mechanics-dec12.md`.
