# Predictions: interference figure data, leaf slot cost against active SMs, 65 inside-box extra slots, pgfew (2026-12-06, tethys, RTX 4090 GPU 1; written before any code or GPU run of these tasks)

Findings F675 onward. Common rules: GPU 1 idle (nvidia-smi process list), stage 0 gate (stagegate.suite) before every stage 1, hit and miss variant checks for every new build, timeout 30 s (wrapper), every ray of the last launch against OptiX, stop at the first fault, hang or wrong record.

## Task 1: interference figure data (F229 / F254 sweep with the light kernel)
Setup: our checked TTU kernel, light build (regs 96, --coal --hoist --lean-ld), 32 SMs (SMs 0, 2, ..., 62), 20 warps, random rays on soup:100000, beside a plain stream on the 32 sibling SMs (sib, 4 blocks per SM) or on SMs 64 to 127 (hi, 2 per SM). Stream arms = Conc_4's footprint sweep l2fp40, 56, 72, 96, 120, 512, 1024 MB and dramfew, each unthrottled and with the 150 us sleep (the throttle of the old figure, fig09), plus F229's throttles on the 1 GB stream (mem, sleep 150 and 800 us). 3 repetitions, an alone run before every arm, clock matched (conc3_analyze way). Output: model/interference_light.csv (one row per arm: placement, footprint, sleep, ratio, rays/us, lines/s) and a script that draws it.
- T1a: unthrottled DRAM arms (512, 1024 MB, dramfew): sib 0.014 to 0.017 (old 0.024), hi 0.09 to 0.11. 70 percent.
- T1b: unthrottled L2 sized arms (40 to 72 MB): sib ratio below the old value by a factor 1.1 to 1.6 in every arm; 65 percent.
- T1c: throttled arms (150 us): within 25 percent of the old ratio (old 0.31 to 0.70 sib); the light kernel is faster alone but the stream, not the kernel, limits these. 55 percent.
- T1d: absolute RT rate under the stream (rays/us on 32 SMs) within 15 percent of the old kernel's in every unthrottled DRAM arm (the F654 result generalizes). 65 percent.
- T1e: the figure's finding (not one curve in lines in flight, Spearman about -0.7) holds: Spearman between -0.5 and -0.9. 60 percent.

## Task 2: leaf slot cost against the number of active SMs
Setup: F649/F653's light loop kernel (--nocommit, 16 byte record per ray, no distance test, 20 warps, 64 rounds), uniform 1M points, K 5 boxes, +z point queries, 128 block build with the SM filter (blocks on SMs outside the set exit before any TTU instruction), one block per active SM. Sets: {0} (1 SM), {0,1} (2 siblings), {0,2} (2 other TPCs), {0,2,...,14} (8, other TPCs), {0,2,...,62} (32, other TPCs), all 128 (64 TPCs, both SMs). Leaf slot fraction 0, 0.5, 1; random and Morton order; cycles per ray per SM from the sampled SM clock (clksamp launch windows, each launch's own clock), median of 3 runs. Slope per slot over the whole range and over the upper half.
- L1: 1 SM random reproduces F649 (59, 129, 208 cycles per ray; slope 6.9) within 15 percent. 70 percent.
- L2: 2 other TPCs are within 10 percent of 1 SM at every fraction (no sharing). 70 percent.
- L3: 2 siblings: per SM cost at fraction 1 is 1.3 to 2 times the 1 SM cost (one traversal unit per TPC); slope of the upper half 9 to 13 cycles per slot. 60 percent.
- L4: 8 and 32 other TPCs stay within 20 percent of 1 SM at fraction 1 (slope 6.5 to 8.5); only the 128 SM set (siblings busy) reaches about 10. This would say the 6.9 against 10 is the TPC partner, not memory. 50 percent. The alternative (memory side: slope rises smoothly with the number of SMs, 32 SMs already near 10) 35 percent.
- L5: fraction 0 random (nodes only): 1 SM 59, rising with SM count to 151 at 128 (memory side), 32 SMs 80 to 120. 55 percent.
- L6: Morton fraction 0 at 1 SM below the random 59 (about 41, as 128 SMs). 60 percent.

## Task 3: the 65 inside-box extra slots (F661), CPU only
Data: F651/F661's 40,960 uniform 1M queries (+z), the decoded slot boxes, the answered slot sequences. For each of the 65 (uniform) extra slots with the point inside the decoded slot box: slot index in node, level, node size, margin of the point to each face of the box (grid units), margins of every ancestor slot box (the node's own box in its parent, up to the root), whether the point is inside the parent node's union, and whether the CPU walk visits the node.
- I1: for at least 80 percent of the 65 the CPU walk does not visit the slot's NODE: an ancestor slot box (a node entry one level or more up) lies a fraction of a grid step away from the point, so the extra is the same overshoot one level up. 55 percent.
- I2: the rest (and I1's slots) have the point within 1 grid unit of the box face (inside) in at least 90 percent. 50 percent.
- I3: the 65 are concentrated in rays that also have an outside extra (at least 70 percent share a ray with one). 55 percent.
- I4: they are not tied to a slot index or a leaf size (no single slot index holds more than 40 percent). 60 percent.

## Task 4: pgfew on other TPCs (F655)
Setup: hi placement (2 blocks per SM on SMs 64 to 127), random rays soup:100000, light kernel, 32 RT SMs, 3 repetitions, clock matched. Arms: pgfew unthrottled and with sleeps 5, 10, 20, 40, 80, 150 us; pgmany, pgodd, pgfar unthrottled; pgfew with 1 block per SM; compute rate (lines/s = iterations/s x 12288) recorded.
- Hypothesis H1: the effect is the stream's L2 request rate (pgfew 60 G lines/s, about 2 times pgmany's), not where the lines live. Dose response: pgfew ratio rises monotonically with sleep; at the line rate of pgmany (about 25 to 30 G/s) pgfew gives at least 0.93. 55 percent. The H1 test fails if pgfew at pgmany's rate is still below 0.9.
- H2 (slice or set hot spot: 4 MB contiguous lines serve all requests from few L2 slices): ratio does not follow lines/s but sits below 0.9 at every rate where pgfew has at least 8 G lines/s. 20 percent.
- pgmany, pgodd, pgfar hi: 0.97 to 1.00 again. 80 percent. pgfew hi unthrottled 0.60 to 0.75 again. 80 percent.
- 1 block per SM (half the rate, about 30 G/s): ratio at least 0.9. 50 percent.

## Addendum (2026-12-06; DISCLOSURE: c4pg and c4pg2 had both run and I had read their tables before I wrote this; only P3 and P4 below are predictions in the proper sense, made before c4gpc ran)
c4pg (pgfew dose response, other TPCs): pgfew at full rate 0.68; sleeps follow the duty cycle (5 us 0.676, 10 us 0.689, 20 us 0.693, 40 us 0.851, 80 us 0.925, 150 us 0.963); 1 block per SM 0.699; pgmany, pgodd, pgfar 0.98 at 24 G lines/s. H1 ("pgfew at pgmany's rate gives at least 0.93") is NOT supported: pgfew at 19.8 G/s average is 0.85 and its throttled arms are bursts of full rate.
c4pg2 (what I saw before writing P3): random line streams over 4, 8, 16, 32 and 64 MB (1 to 32 pages per warp load) all give 0.64 to 0.75 on other TPCs, at 21 to 49 G lines/s. So footprint (the hot 4 MB set), pages per load and the plain line rate do not explain why pgmany, pgodd and pgfar (24 G lines/s) give 0.98. The c4pg2 arms were planned as P1 (footprint) and P2 (rate) tests; I did not write predictions for them first. Both ideas are refuted by the result.
Next, c4gpc (RT on 8, 16, 24, 32 SMs, SMs 0, 2, ..., 2G-2; stream pgfew and pgmany on SMs 64 to 127), predictions written before it ran:
- P3: the loss belongs to RT SMs near the stream SMs (a shared GPC or L2 port): G 8 and G 16 give at least 0.93 with pgfew, G 32 0.68 to 0.75. 35 percent.
- P4: the ratio is flat in G (a chip wide L2 effect, 0.68 to 0.75 at every G). 55 percent.
