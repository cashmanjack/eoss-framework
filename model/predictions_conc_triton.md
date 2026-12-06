# Predictions: F229 and F243 on RTX 6000 Ada with the light kernel (2026-12-05, triton, GPU 1; written before any build or run of this task)

Everything here is RTX 6000 Ada (142 SMs, 96 MB L2, driver 580.196.11). The 4090 originals (F229, F243, F244; tethys is rerunning them in parallel) are NOT the same run: different chip, different RT kernel (light: 16 byte record per ray, F644), different SM count. Numbers are only compared as "same direction and rough size".

## Setup (as close to F229 and F243 as the chip allows)
- RT: the light "new" kernel of TPCFast_1 (OptiX group copy, check_seq, 20 warps per SM, 128 rounds of 640 rays per block, `--coal --hoist --lean-ld`), 35 blocks on SMs 0, 2, ..., 68 (Q = NSM/4 as the 4090's 32). Stage gate before stage 1. Every ray of the last launch compared with OptiX.
- Compute stream: setup3's own `--compute TYPE:PLACE[:LIM[:NS]]` (unchanged code): sib = odd SMs below 71 (the TPC siblings), 4 blocks of 384 threads per SM; hi = SMs 71 to 141 (other TPCs, twice the SMs), 2 blocks per SM. Same stream kernels as F229 and F243 (mem, memcg 1 GB, pgfew, pgmany, pgfar, dramfew, seqpg, alu, l1; sleep 150 us).
- Random rays: scene soup:100000 and make_rays (uniform origins in [-1, 1], random directions), as F229. Coherent rays: scene tri1, one ray repeated. An alone run before every arm; SM clock sampled with nvidia-smi every 20 ms while busy (F239, F244: clock confound).
- No new TTU sequence type: the `new` build and `--sm-set` filter already exist. Harness work is a runner (ttu/bench/Conc_6/run.py) that composes TPCFast_1's build and gate with the Conc_3 arms; setup3.cu and the traversal group are unchanged.

## Predictions (chance in brackets)
- C1: random rays, mem stream on the siblings: RT ratio 0.01 to 0.06 (4090: 0.021). (65 percent)
- C2: random rays, mem stream on other TPCs: 0.08 to 0.25 (4090: 0.135). (60 percent)
- C3: random sib below hi by a factor 3 or more. (65 percent)
- C4: coherent rays: sib above hi (the flip), sib 0.25 to 0.7, hi 0.15 to 0.4. The light kernel runs coherent rays about twice as fast per SM as the lean kernel, so I expect the numbers to move but the order to hold. (50 percent)
- C5: alu stream: RT ratio 1.00 to 1.10 on both placements (clock). (60 percent)
- C6: l1 stream: random sib 0.2 to 0.6, hi 0.6 to 0.95. (50 percent)
- C7: F243 page test, random rays on the siblings: pgfew 0.1 to 0.3, pgmany 0.04 to 0.12 and pgfew over pgmany at least 1.5, dramfew 0.01 to 0.05, seqpg 0.08 to 0.3. Other TPCs: pgfew and pgmany 0.5 to 0.85, dramfew 0.08 to 0.25. (each 45 percent)
- C8: with 150 us sleep per iteration the L2 streams (pgfew, pgmany) leave RT at 0.85 to 1.0, the memcg stream 0.15 to 0.45 on the siblings. (50 percent)
- C9: alone rate per SM, random rays: 35 to 60 rays/us (F585 gave 46.9 for the light kernel on miss rays of a 100,000 soup); coherent tri1 per SM 60 to 120. (50 percent)
- C10: stream arms run at a higher median SM clock than the alone runs (F239). (50 percent)
- C11: 0 wrong or unstored records in every run; no fault or hang. (90 percent)
- C12: the stream's own bandwidth (compute side) on the 6000 Ada is 0.8 to 1.0 of its alone rate beside random rays (4090: 0.86 to 0.95). (45 percent)

## Decision rules fixed now
- "Same as the 4090" for a row means within a factor 1.5 of the 4090 F244 matched ratio when the ratio is below 0.3, within 0.1 absolute above it. Otherwise "different on this chip or kernel", stated as that, not explained.
- If the first smoke (one RT block, one stream arm, hit and miss rays) shows a wrong record, a fault or a hang, stop and report.
- Arms read as clock matched only against alone launches within 1 percent of the arm's median clock; otherwise pooled and flagged.
