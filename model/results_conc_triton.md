# Results: F229 and F243 on RTX 6000 Ada with the light kernel (2026-12-05/06, triton GPU 1; predictions model/predictions_conc_triton.md, committed first)

EVERYTHING HERE IS RTX 6000 Ada (142 SMs, 96 MB L2, driver 580.196.11), light loop kernel (16 byte record per ray, TPCFast_1 `new` build, 20 warps, 35 blocks on SMs 0, 2, ..., 68). The 4090 originals (F229, F243, F244) used the lean 4 store kernel on 32 SMs; tethys is rerunning them, so numbers below are NOT a same run comparison. Where I name a 4090 number it is the old published one, as a reference only.
Code: ttu/bench/Conc_6/run.py (new), model/conc6_analyze.py (wraps conc3_analyze). setup3.cu, the traversal group and the compute kernels are unchanged. Raw (private): notes/conc6.
Checks: stage 0 gate (56 cases) before any stage 1; smallest launch first (1 block hit ray, miss ray, with and without stream, then 35 blocks); every ray of the last launch of every run equal to OptiX: 288 runs plus 8 smoke runs, 0 wrong, 0 unstored, no fault, no hang. Hit fraction: tri1 1.000, random soup 0.830. The 150 us sleep arms and all others are in the tables.

Setup: random rays = scene soup:100000, uniform origins in [-1,1], random directions (as F229); coherent = scene tri1, one ray repeated. 256 rounds of 640 rays per block, 5,734,400 rays per launch, 9 launches per run (first dropped), 3 repetitions, an alone run before every arm. Alone: random 1,741 rays/us (49.7 per SM), coherent 3,865 (110.4 per SM). Streams (setup3 --compute): sib = odd SMs below 71 (the TPC siblings), 4 blocks of 384 threads per SM; hi = SMs 71 to 141 (other TPCs), 4 blocks per SM in the F229 group, 2 per SM in the F243 group (as the originals).
Clock (NVML, 1 ms, inside launch windows): the alone launches ran at 2,505 MHz in every launch of the F229 group (144 of 144) and in all but a few of the F243 group; every arm ran at 2,655 to 2,670 MHz (2,580 for seqpg). So the ratios below are against a run about 6.6 percent slower in clock (as F239 and F244 found on the 4090). "Matched" ratios exist only where an alone launch ran within 1 percent of the arm's clock (coherent rows of the F243 group); elsewhere the pooled ratio is the only one and it can be up to 6.6 percent too high for rows near 1 (rows of 0.3 and below are not proportional to clock).

## F229 group (RT ratio against alone, pooled; compute = stream speed against its alone speed beside the RT kernel)
| stream | random sib | random hi | coherent sib | coherent hi | compute beside random sib / hi | beside coherent sib / hi |
|---|---|---|---|---|---|---|
| mem (1 GB, DRAM) | 0.012 | 0.101 | 0.261 | 0.160 | 0.968 / 0.862 | 0.546 / 0.719 |
| alu | 1.035 | 0.937 | 1.058 | 1.053 | 0.943 / 0.877 | 0.989 / 0.993 |
| l1 (32 KB windows) | 0.294 | 0.592 | 0.929 | 0.896 | 0.546 / 0.568 | 0.483 / 0.533 |
Stream rate beside random sib: 105 GB/s (6.6 G lines per second), hi 96 GB/s.

## F243 group (page test; sib 4 blocks per SM, hi 2 per SM; pooled; coherent in brackets also clock matched where it exists)
| stream | random sib | random hi | coherent sib (matched) | coherent hi (matched) | stream G lines/s (random sib) |
|---|---|---|---|---|---|
| memcg (1 GB, DRAM) | 0.013 | 0.099 | 0.249 (0.235) | 0.157 (0.148) | 6.6 |
| dramfew (256 MB, DRAM) | 0.015 | 0.112 | 0.266 (0.252) | 0.171 (0.161) | 7.5 |
| pgfew (4 MB, L2, 2 pages per load) | 0.154 | 0.812 | 1.057 (1.000) | 0.980 (0.927) | 71.2 |
| pgmany (32 pages per load, L2) | 0.055 | 1.022 | 1.057 (0.999) | 1.058 (1.000) | 28.1 |
| pgfar (8,192 pages) | 0.055 | 1.026 | 1.057 (1.000) | 1.056 (0.999) | 27.9 |
| seqpg (coalesced, new 2 MB page per load) | 0.137 | 0.402 | 0.299 (0.283) | 0.457 (0.442) | 11.7 |
| memcg, sleep 150 us | 0.036 | 0.117 | 0.373 (0.352) | 0.458 (0.434) | 6.4 |
| pgfew, sleep 150 us | 0.976 | 1.027 | 1.035 (0.979) | 1.035 (0.979) | 4.8 |
| pgmany, sleep 150 us | 0.829 | 1.053 | 0.999 (0.945) | 0.984 (0.931) | 5.1 |

## What this says (this chip, this kernel)
- Random rays: the sibling collapse and the placement effect are there. Streaming a DRAM sourced pattern on the TPC siblings leaves RT at 0.012 to 0.015, on other TPCs 0.10 to 0.11: a factor 8 (4090 old: 6.5 at 0.021 and 0.135). The L2 streams rank as on the 4090: pgfew 0.154, pgmany and pgfar 0.055 on the siblings (pgfew over pgmany 2.8; 4090 2.5); other TPCs feel almost nothing from L2 streams (pgfew 0.81, pgmany 1.02).
- Coherent rays with the light kernel: the flip holds for DRAM streams (sib 0.249 to 0.266 over hi 0.157 to 0.171, 1.6) but the L2 streams (pgfew, pgmany, pgfar) cost the coherent rays nothing on either placement (1.00 matched), where the 4090's lean kernel showed 0.77 and 0.69. The coherent numbers do depend on the kernel, as F648 said.
- seqpg reverses with the light kernel: siblings 0.137 (random) and 0.299 (coherent), other TPCs 0.402 and 0.457.
- Sleep 150 us: L2 streams leave RT near alone (pgfew 0.976, pgmany 0.829 random sib), the DRAM stream (memcg) still costs the random siblings 0.036 (4090: 0.19).
- l1 stream: random siblings 0.294, other TPCs 0.592; coherent 0.93 and 0.90. alu: 1.0 to 1.06 except random other TPCs 0.937 (clock 2,655 against 2,505 would give about 1.0; not separated why that arm is below 1).
- Compute side: beside random rays streaming keeps 0.86 to 0.97 of its alone speed, beside coherent rays 0.55 (sib) and 0.72 (hi), the 4090's F229 had 0.56 and 0.75.
- Not separated here: why the DRAM stream costs the siblings so much more than an L2 stream at the same lines per second (F243's open question; the same here).

## Against the pre set rules (cross chip, reference only; "same" = within a factor 1.5 below 0.3, within 0.1 above)
Same direction and size as the old 4090 numbers: random hi mem (0.101 against 0.135), pgfew sib (0.154 against 0.190), pgmany sib (0.055 against 0.076), seqpg sib (0.137 against 0.172), dramfew hi (0.112 against 0.141), compute side beside coherent (0.55 and 0.72 against 0.56 and 0.75), the coherent flip order for DRAM streams.
Different: random sib mem (0.012 against 0.021), dramfew sib (0.015 against 0.023), coherent mem sib and hi (0.261 and 0.160 against 0.43 and 0.26), coherent L2 streams (1.00 against 0.77 and 0.69), random hi pgfew and pgmany (0.81, 1.02 against 0.65, 0.67), memcg with sleep 150 us on random siblings (0.036 against 0.19).
Whether the differences are the chip (SM count, 96 MB L2, GDDR6) or the kernel (light against lean) is not separated; tethys's rerun on the 4090 may tell the kernel part.

## Scoring of my predictions
Held: C1 (0.012 to 0.013), C2 (0.099 to 0.101), C3 (8 times), C4 (flip, sib 0.261, hi 0.160), C5 for three of four cells, C6 random sib (0.294), C7 pgfew 0.154, pgmany 0.055, ratio 2.8, dramfew 0.015, seqpg 0.137, hi pgfew 0.812, hi dramfew 0.112, C8 pgfew 0.976, C9 (49.7 and 110.4 per SM), C10 (clock 2,655 to 2,670 against 2,505), C11 (0 wrong, no fault), C12 (0.968 and 0.862).
Missed: C5 random hi alu (0.937, predicted 1.00 to 1.10); C6 random hi l1 (0.592, predicted 0.6 to 0.95, narrowly); C7 hi pgmany (1.022, predicted 0.5 to 0.85); C8 pgmany sleep sib (0.829, predicted 0.85 to 1.0, narrowly) and memcg sleep sib (0.036, predicted 0.15 to 0.45).

## Mistakes and notes
- The stage 0 gate with 56 cases took 4 minutes 16 seconds. The runner records every launch in 'ms' including the warm up one, the analysis wrapper drops it (the first Conc_3 rows kept 5).
- The random ray set is one draw (seed 2026), distinct per block, 256 rounds; the 4090 originals had 96 rounds. Launches are 3 to 8 ms, short for the 1 ms clock sampler: the clock per launch is a mean of a few samples.
