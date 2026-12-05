# F540's sibling cases with the 16 byte record kernel (2026-12-05, triton, RTX 6000 Ada, GPU 1; F583)

Predictions: predictions_sus3.md. Runner ttu/bench/Sus_3. Persistent loop kernel, 20 warps per SM, 64 rays per lane, 40,960 rays per SM, 200,000 triangle soup or par:256 scene, medians of 3 launches sets.
old = F540's kernel (56 B stored per ray). new = one coalesced 16 B record per ray (F643) with the SM filter. Stage gate before stage 1; every ray equal to OptiX; no fault or hang.

| rays | one SM old | one SM new | sibling pair old (F540) | sibling pair old rerun | sibling pair new | two TPCs new |
|---|---|---|---|---|---|---|
| identical miss (par:256) | 13.2 | 13.3 | 1.02 | 1.02 | 1.01 | 1.98 |
| identical hit (soup, s 0) | 41.7 | 93.9 | 1.30 | 1.30 | 1.42 | 2.01 |
| s 0.02 | 41.3 | 90.4 | 1.31 | 1.31 | 1.47 | 2.00 |
| s 0.1 | 37.4 | 64.6 | 1.11 | 1.12 | 1.17 | 2.01 |
| s 0.4 | 28.6 | 41.6 | 1.07 | 1.07 | 1.12 | 2.00 |
| s 1 (random) | 24.1 | 33.0 | 1.06 | 1.06 | 1.09 | 2.01 |

One SM in rays per microsecond; pair columns in units of one SM of the same kernel. Spreads within 0.01.
Sibling pair in rays per microsecond, old / new: miss 13.5 / 13.4; identical hit 54 / 133; s 0.02 54 / 133; s 0.1 42 / 76; s 0.4 31 / 47; s 1 26 / 36.

- The lighter kernel makes one SM 2.25 times faster on identical hit rays, 1.37 times on random rays, nothing on the long miss query.
- **The sibling ratio did not fall: on short queries it rose** (1.30 to 1.42). Long query: 1.01, a pair is still one SM.
- So one SM at 94 rays per microsecond is not at whatever the two siblings share (they reach 133). What limits one SM or the pair on short queries is still not found; 133 is only a lower bound for the pair, and a lighter kernel might move it again.
- Length check (128 rays per lane, identical hit and s 0.02): pair 1.40 and 1.44 new, 1.29 and 1.30 old; one SM 97.9 and 94.6 new. A short launch does not explain the rise.

Variant check (one warp, 2,048 rays each, hit ray on tri1 and miss ray on par:1024:s): old and new give the same hit, primitive, t and session count for every ray. The 16 B record stores no u or v, and this loop kernel has no per session clock, so u, v and session cycles were NOT compared.
Harness change: build_patch now allows --coal with --smfilter at --regs 96 only (in the 72 register layout they use the same registers). Traversal group unchanged; the other builds checked are byte identical before and after.

Predictions: K1 HELD (2.25). K2 HELD. K3 MISSED (1.42 and 1.47, predicted at most 1.15). K4 MISSED in part (s 0.1: 1.17, above 1.12). K5 HELD. K6 HELD.
