# 9 December: forcing the k0/k1 LSB coding on the public table (не повторять)

Question: can the head loader k1 be made "coded" like k2-k4, so that `LSB(col i) xor LSB(col 5+i) = p_i(lo) xor q_i(hi)`
(address a = 16 hi + lo)?  That would make k1 a 24/25-output loader (240 -> about 205-210 Toffolis a pass).  The
question was asked starting from the public words (`738527f3`, error_1 = error_2 = 20.0 mHa, lambda_eff 46.8615).
Verdict: **no.**  The forced table is as far from 20 mHa as a fresh rounding, and our descent does not get it back.

Scripts (session scratch `chem/k1probe/`): `lsbfit.py` (exhaustive best p, q: 2^16 x 77 rows) and `k1probe.py`
(forcing + exact Polisher scoring with the public `tree_edges`, brot 7, carrier-preserving moves).

## How much has to change

| Boundary | LSB mismatches (5 words) | Coded check |
| --- | ---: | --- |
| k1 (cols 0-4 vs 5-9) | 2,226 of 6,095 (37%), 139 in one-body rows | k2 (5-9 vs 10-14): 0 |
| k5 | 2,237 | k6: 0 |
| k7 | 2,206 | |
| k11 | 2,223 | |

37% is what a random relation gives against the best 92-parameter fit.  So the public heads carry no hidden partial
coding.  Variant A was used: only batch 0 is changed, so the other 13 loaders keep their words, but k0 and k1 both
need new circuits.  Variant B (flip batches 1-14 together and keep k0) would move 14 times more angles.

## What it costs in error

| Step | error_1 (mHa) | error_2 (mHa) | lambda_eff |
| --- | ---: | ---: | ---: |
| public | 20.0 | 20.0 | 46.86 |
| plain xor flips | 2,076 | 445 | 71.0 |
| plain xor, w refit (error_2 only) | 2,204 | 239 | 143.1 |
| best +-1 direction per entry (exact greedy) | 1,481 | 344 | 65.0 |
| ... + w refit | 2,219 | 202 | 135.6 |
| ... + +-2 descent, sweep 1 / 2 / 3 (w refit each) | 2,057 / 1,986 / 1,956 | 160 / 138 / 125 | 128 / 125 / 123 |

* The one-body rows alone (139 entries, X fixed) give error_1 117 mHa.  error_1 rises to about 2,000 because the
  two-body change moves X and with it the eigenvectors of h1'.  The one-body rows would need re-encoding, plus an AL
  refit of w and W for E_gap and lambda_eff.
* For comparison, nearest rounding of the continuous optimum in the public tree gives 236 mHa, and the public descent
  brought that to 20.  So the forced start is a fresh rounding, not a small perturbation.
* The +-2 descent keeps every LSB, so every code.  It loses 10-15% a sweep and slows down (one move per vector a
  sweep, about 9 min a sweep with the refit).  Getting from 125 to 20 needs another factor of 6.  The full move set
  (joint +-1 moves across a coded class, p/q flips) is stronger, but it amounts to rebuilding the public's whole
  descent pipeline with an extra constraint.

## Payoff even if it worked

k1: 240 -> about 205-210 is -30 to -35 a pass, about +0.05 overall.  But variant A also needs a new k0 (public 245).
Our loader compilers are 6-12% behind the public ones, which costs about +15-30 there.  Net about +0.02-0.04 per
head, and about +0.1-0.15 for all four heads.  It needs two capabilities we do not have: a discrete descent as
strong as the public one, and a loader compiler as good as the public one.
