# Chemistry tie position of X2 inside the 33.95316 block (26.12)

Inside the OpenSalt block every member shares the DQI (d2f29d7d) and invsqrt (064a11bf) private draws, so the private
order inside it is the chemistry cost, then submission time.  Members seen on 26.12:

| npz | chemistry cost - 243,995,920 | who ships it | vs X2 (5c13661a, 0.05313462) |
| --- | ---: | --- | --- |
| ac97465f (Kaliden v18) | 0.04753435 | alexchilton, manwithacat ("The real 150k…") | above |
| 5c13661a (ours) | 0.05313462 | X2 | — |
| c51abff3 (goodpjw2008 v39) | 0.0541506 | Kaliden v20, goodpjw2008, gatewood, OpenSalt V11 | below |

`../medal_mc_k.py` (X2 with K block members above it, 10k trials, board 25.12 21:05): D1+X2 silver 0.702 for
K ≤ 30, 0.663 at K = 40, 0.460 at K = 60 with `--second` (default model: flat to K = 60, 0.459 at K = 98).  The
block's clean private start is rank ~193–238, so the silver line has 44–89 places of slack inside it.

**Can our weights beat ac97465f at its margins?**  `run1.sh`, `run2.sh`, `squeeze3.py` (squeeze2 + targets for e1
and the absolute E_gap margin).  Official-formula values (`tools/chem_wfit.py check`):

| point | error_1 margin | error_2 margin | E_gap margin | lambda_eff |
| --- | ---: | ---: | ---: | --- |
| 5c13661a (ours) | 1.10e-11 | 5.09e-12 | 1.73e-11 | 46.862092552861824 |
| ac97465f | 4.0e-13 | 4.0e-13 | 2.72e-12 | 46.86209255178623 |
| ours squeezed to ac97465f margins (`sub_a`) | 4.0e-13 | 2.0e-13 | 6.36e-12 | 46.8620925525904 |

No: at the same margins our point is 8.1e-10 worse; ac97465f is a better weight optimum, not just tighter margins.
The jax e2 (block formula with ||T||^2 cancellation) is noisy at ~2e-13, so squeezes below ~5e-13 cannot be steered.

**Decision.**  Keep 5c13661a in X2 now.  Re-check at the deadline: if more than ~30 block members ship ac97465f
(or better), squeeze ac97465f itself a little further (start from its weights, e1/e2 → 3e-13, E_gap → 2e-12) so X2
sits on top of the block.  Data: WSL `~/ds/sq_ac97/` (models, `fit_a.npz`, `sub_a/`).
