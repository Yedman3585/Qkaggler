# 25 December: chemistry fit and rounding from a clean room (isolated agent) — no table (не повторять без новой идеи)

An isolated agent (`C:\Users\user\Desktop\cr_chem`, official files only, own GPU fitter; no public tables or
pipelines, no closed notes) tried a cheaper DF-THC form (gate B) and a rounded brot-7 table (stage 2).
Log: `cr_chem/work/README.md` (section 5 = stage 2); code `cr_chem/work/{fit5,cd2,trees,treeopt,wfit,pq,...}.py`;
checkpoints `~/cr_chem/ckpt/` (`f5_gateA.npz` 14.1248 mHa at 9×127×45).

* **Gate A passed:** own continuous fit at 9×127×45, error_2 14.2212 → 14.1248 mHa (f64-anchored L-BFGS, fit5).
  The public control is about 13.24, so the clean fitter is ~0.9 mHa weaker on the same form.
* **Gate B failed:** every form with T·Q ratio ≤ 0.9 (brot 7, J 5, 2.904 T per row) stays at ≈ 22 mHa or worse
  already before rounding: 10×95×41 22.43 (80k iterations, converging), 7×127×50 24.04 (warm start),
  others 25–67.  All such forms have 106–113k parameters against 137k at 9×127×45.
* **Stage 2 failed:** no table with error_1 and error_2 ≤ 20 mHa.  Joint fit with the λ term: error_2 14.234 at
  λ_eff 46.921 (plank 46.862).  Two-body rounding: naive 457 (path) / 222 (heap tree), word coordinate descent
  138.6 (path) / **61.0 mHa** (heap, 90 sweeps) against the ≈ 200 mHa² budget; STE 481, progressive freezing 119–186,
  penalty annealing 150.  error_1 on the heap 27.55 mHa.  Making the low bit separable costs about +106% damage
  (32% of entries disagree with a separable pattern).  64% of the damage comes from edges with a small branch mass
  (f < 0.05).
* **Its main transferable idea is already in the public table:** the verifier accepts any spanning Givens tree
  rooted at 0 with parents before children, and the rounding damage is Σ_t A_t²·δθ_t² (A_t² = mass in the parent at
  edge t), so a shallow tree beats a path by ~5× for a uniform vector.  The public `tree_edges` (0fd9ad9c, the
  same in c51abff3 and 5c13661a) is already such a tree: 75 edges, max depth 6, mean depth 2.99, 7 root children,
  44 leaves.  No gain.
