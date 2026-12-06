# Results: opacity micromaps on RTX 6000 Ada (2026-12-06, triton, GPU 1, driver 580.196.11)
Predictions: predictions_omm_triton.md (committed first). Part 1 is OptiX only (ttu/bench/Omm_1 unchanged, interleaved design of F228: all variants in one process, round robin, 30 rounds, 6 processes per size, N 100,000 and 1,000,000 random triangles, 8,388,608 random rays, closest hit). Part 2 (our own kernel) was stopped by the host's own safety check before any TTU instruction ran; see below. Raw: notes/omm2 (private).

## Part 1. Variants and times (time over A = any hit alpha test, median of the 6 processes; range in brackets)
| variant | N 100,000 | N 1,000,000 | any hit calls per ray, over A | rays differing from A |
|---|---|---|---|---|
| A any hit alpha test (A0 = flag off) | 1.000 (5.27 ms) | 1.000 (7.07 ms) | 1.00 (1.50 / 1.83 per ray) | 0 |
| D opaque, no any hit (the "no alpha" reference) | 0.567 | 0.590 | 0 | 42.7 % / 47.1 % |
| B2 4 state micromap + any hit for unknown | 0.976 | 1.002 | 0.548 | 0 |
| B4 | 0.910 | 0.986 | 0.144 | 0 |
| B6 | 0.896 | 0.988 | 0.036 | 0 |
| B8 | 0.940 | 1.055 | 0.009 | 0 |
| C2 2 state micromap, no any hit (unknown = opaque) | 0.680 | 0.731 | 0 | 29.85 % / 33.80 % |
| C4 | 0.816 | 0.902 | 0 | 9.81 % / 11.64 % |
| C6 | 0.864 | 0.957 | 0 | 2.62 % / 3.17 % |
| C8 | 0.931 | 1.056 | 0 | 0.67 % / 0.81 % |
C over D (same triangles, opaque): 1.20, 1.44, 1.53, 1.64 (100,000) and 1.25, 1.53, 1.65, 1.81 (1,000,000) at L 2, 4, 6, 8. GAS with micromaps 1.233 times the plain one (65.1 to 80.3 MB at N 1M). The micromap array itself is 640 B (L 2), 768 (L4), 4,608 (L 6), 66,048 B (L 8) for B.
Reading: the micromap resolves transparent and opaque micro triangles in hardware (B equals A on every ray, any hit calls fall as the unknown area), and time stays between 0.9 and 1.06 of the any hit version: a micromap does not make traversal faster than an any hit alpha test in this program (cheap any hit: a distance test), it only removes the callbacks (0.9 to 0.99 of A at L 4 to 6). Against opaque triangles (no alpha at all) every micromap level costs 1.2 to 1.8 times. Same shape as F228 (4090: B 1.02 to 1.10 of A); here B is somewhat lower at N 100,000.

## Part 2. Session behavior with our own kernel: NOT RUN. What stopped it, and the protocol change found
- Built: setup3 `--omm L` (host only: 2 state micromap array attached to the soup GAS; DISABLE_ANYHIT via --gopaque) and `--ommflag` (pipeline flag only), the light loop kernel build (check_seq ALL PASS), runner ttu/bench/Omm_2/run.py. Stage 0 (no TTU instruction executes in stage 0) of the first micromap case stopped at the host's check: "c3_34 0x11400" where the store words were computed for 0x11000.
- **What that word is.** c3_34 is the 32 bit word at offset 0x34 of OptiX's launch parameter block (the pipeline's flag word); our TTUST sequence takes its bits 8 to 15 (0x10) into a stored data byte (ttu/harness/setup3/ias_words.py: R = (c3_34 >> 8) & 0xff). With **allowOpacityMicromaps set in the pipeline the word is 0x11400, so that byte is 0x14, not 0x10.** Checked with OptiX only launches (no TTU code, stage 0 binary): same scene, no flag 0x11000; flag only, no micromap array in the GAS, 0x11400; flag and 2 state micromap array 0x11400. So the pipeline flag alone changes the traversal setup word, whether or not the GAS holds micromaps.
- Consequence: OptiX's own traversal for an OMM enabled pipeline sends a different setup byte than for a plain one (one TTUST data value, not another instruction). Our harness refuses to run (correctly). Running our checked kernel on a micromap GAS would need the store words recomputed for 0x11400 and the host check changed to accept that value with --omm; that is a new data word in the sequence we run, so I did not do it.
- What would be asked of the unit then (nothing run yet): the group copy from OptiX unchanged except that data byte; one block, a ray through a triangle corner (opaque), one through the hole centre (transparent), one miss, then random rays; sessions per ray (word 13 of the record) and every ray against OptiX's own answer on the same GAS (the plan of predictions S1 to S5).

## Scoring
Part 1: O1 held (calls 0.548, 0.144, 0.036, 0.009 against 0.55, 0.14, 0.04, 0.01; B equal A on every ray). O2 missed (B over A 0.90 to 1.06, predicted 1.02 to 1.15; D over A 0.57 to 0.59 held). O3: wrong fractions held (29.9, 9.8, 2.6, 0.7 and 33.8, 11.6, 3.2, 0.8 percent); C over D 1.2 to 1.8 missed above 1.4 at L 4 and finer. O4 held (1.233). Part 2: S1 to S5 not tested; S6 missed (predicted nothing changes: the pipeline flag changes a setup word).
