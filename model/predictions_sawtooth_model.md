# Predictions: Joint DMD model of sawtooth tiled traversal (CPU only), tethys, 2026-12-09. Written before any replay code or number.

Paper 2 kill test, task 1. Scenes and rays are those of F448 (8,000,000 triangle soup, 7.57 M random rays) and F440 (Rungholt, 5.73 M depth 3 bounce rays in pixel order). Trees: OptiX GAS built and dumped in one process.

Model (a choice, not a law): one TPC = 2 SMs x 16 warps in flight; a warp step fetches the distinct 128 byte lines its live rays need (F263); DMD = sum of sqrt(reuse distance in lines); L1 = one 130 KB LRU per TPC, L2 = one 72 MB LRU shared by 64 TPCs. Joint DMD = nodes (incl. leaf blocks) + rays + queue, per ray.

Predictions (percent = my confidence):
- M1 (70): on the soup, mean depth-2 treelets entered per ray before the closest hit is 3 to 8; node plus leaf visits of treelet passes are 1.0 to 1.6 times natural (culling inflation alpha).
- M2 (60): on the soup, the model's best d is 1 or more (it predicts sorting by treelet pays in DMD); best d is 3 (50).
- M3 (60): on the soup, best B_R is full (reuse distance only falls with a bigger batch in this model).
- M4 (55): on Rungholt the model predicts d* = 0. I doubt the claim in the task: the model has no sort time, only its memory, so it may still favor d > 0 there.
- M5 (65): antipodal sawtooth changes Joint DMD by less than 5 percent against octant cyclic at the best d on the soup (the reused tail of one sweep is a small share of 387 MB against 130 KB, though a larger share of the 72 MB L2).
- M6 (75): Morton order has lower Joint DMD than natural order on the soup, and treelet sorting at d = 3 has lower node DMD than Morton.
