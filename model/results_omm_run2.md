# Results: our checked kernel on an opacity micromap GAS (2026-12-06, triton, RTX 6000 Ada GPU 1, driver 580.196.11)
Predictions: model/predictions_omm_run2.md (committed first). Workload: soup:1 (one triangle) for the one warp checks, soup:100,000 (100,000 random triangles, random rays, closest hit, no any hit) for the rate rows; micromap L = 2, 4, 6 (2 state, unknown = opaque, disc shaped holes by primitive id mod 4); D = the same triangles without micromaps. Light `new` build of TPCFast_1, OptiX group copy unchanged, no new TTU sequence type.
## What changed (and a correction to F598)
- Setup words recomputed (CPU, our transcription of OptiX's setup code run with the pipeline word's low 16 bits 0x1400): it changes ONE stored word per store (word 1 of TTUST 0 and of TTUST 0x80, its top byte), not "one data byte 0x10 to 0x14" as F598 said. The other six words are the same; the old value reproduces the words used so far. Words are in notes/flagenc/store_words_omm_0x11400.txt.
- setup3 accepts 0x11400 only with --omm/--ommflag and 0x11000 otherwise. The micromap runs use a copy of the same binaries (same sha256) in a directory with the new words; the plain (D) rows use the old words.
## Safety path
check_seq ALL PASS on both builds; stage gate: 20 warp build 8 plain cases + 24 micromap cases passed (285 s), one warp build 8 + 24 passed (39 s); no fault, no hang, nothing stopped.
## One warp, one block (1 warp build, 4,096 rays per case, every ray equal to OptiX on the same GAS)
| case (soup:1) | D | L 2 | L 4 | L 6 |
|---|---|---|---|---|
| ray through a corner (opaque) | hit | hit | hit | hit |
| ray through the hole centre | hit | hit | miss | miss |
| ray that misses | miss | miss | miss | miss |
Sessions per ray 1.00 in all 12 cases. (At L 2 the hole is smaller than one micro triangle, so the unknown/opaque rule keeps it opaque; OptiX agrees.)
## Random rays, soup:100,000, 20 warps per block, 128 rounds, 3 repetitions, every ray equal to OptiX (hit, primitive, t; 0 differences; 81,920 rays at 1 SM, 2,867,200 at 35 SMs)
| rows | D | L 2 | L 4 | L 6 |
|---|---|---|---|---|
| hit fraction (1 SM) | 0.831 | 0.791 | 0.723 | 0.698 |
| sessions per ray (both sizes, max 1) | 1.000 | 1.000 | 1.000 | 1.000 |
| rays per us, 1 SM, median of 3 | 50.2 | 48.3 | 40.7 | 39.2 |
| ratio to D, 1 SM | 1 | 0.96 | 0.81 | 0.78 |
| rays per us, 35 SMs (35 blocks), median of 3 | 1800 | 1527 | 1453 | 1325 |
| ratio to D, 35 SMs | 1 | 0.85 | 0.81 | 0.74 |
Repetition spread at 35 SMs L 4 and L 6: 1366 to 1455 and 1320 to 1406 (placement noise); at 1 SM within 6 percent.
## Result words (13 stored words per ray, 81,920 rays, 1 block, D against L)
- Hole rays: D hit, micromap miss (3,326, 8,883, 10,918 rays at L 2, 4, 6); never a ray that hits with micromap and misses without. The hit flag word and words 8, 12, 13 are equal on every ray.
- Rays that hit in both: 11,685 (L 2), 21,018 (L 4), 22,777 (L 6) hit another triangle (primitive and t words differ): the ray went through a hole and was caught by one behind it.
- Rays with the same primitive and t: 99.9 percent have all 13 words equal; 63, 75, 70 rays (0.1 percent) differ in the u, v and leaf address words only. Not explained (no new word kinds).
## Scoring
M1 held (no fault, no hang, the unchanged group with the new words ran). M2 held (every ray equal, 1 warp and 35 SMs, L 2, 4, 6). M3 not run (by design). M4 held (sessions per ray 1.000 for D and every L). M5: 0.96, 0.81, 0.78 (1 SM) and 0.85, 0.81, 0.74 (35 SMs); predicted 0.8 to 1.1, so L 6 missed, L 2 at 35 SMs is inside. M6 held (same word kinds, same words on 99.9 percent of rays with the same answer).
## Limits
One scene family (soup:100,000, disc holes), 2 state micromaps only; 4 state (unknown states need an any hit decision) not run. The micromap GAS rate falls with L partly because the hit fraction falls; rates are per ray. Raw: /dev/shm/omm2/raw (copied to notes/omm2_run2 summary json).
