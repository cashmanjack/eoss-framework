# Predictions: F229 and F243 rerun with the light kernel (Task 3, 2026-12-05, tethys, RTX 4090 GPU 1; written before any code or GPU run of this task)

What is rerun. Old kernel = Conc_1's "lean" build (regs 72, 20 L1 allocating ray loads, 4 stores per ray, a new 32 byte ray record per ray). Light kernel = F643/F644's "new" build
(--coal --hoist --lean-ld, regs 96, constants loaded once, one 16 byte record per ray). Everything else as in the originals: RT on 32 SMs (blocks on SMs 0, 2, ..., 62), 20 warps, 96 records per lane,
random rays (soup:100000) and coherent rays (tri1), compute kernels on the sibling SMs (sib) or on SMs 64 to 127 (hi, other TPCs), stages as Conc_1 (stage 0 first, tiny launches first), every record of the last launch against OptiX.
Groups: F229 main (alone, alu, l1, mem on hi, sib, split), F244's clock matched mem group (mem and memcg at 1, 2, 4 blocks, sleep 150 and 800 us, memseq), F243's pg and odd groups (page streams), 3 repetitions (main 5), an alone run before every arm,
clock sampled, matched ratios by model/conc3_analyze.py. A same session rerun of the OLD kernel runs the mem group as control (published F229 / F244 numbers are the old column elsewhere).
Note: the request text calls 0.147 the coherent number; in F229 0.147 is RANDOM rays with compute on other TPCs (hi). Coherent rays: 0.464 siblings, 0.277 other TPCs.

## Decision rule for the headline (written now)
F229's headline is random rays, 1 GB mem stream, sibling SMs, matched clock: 0.021 (about 47 times slower). The light kernel result is called
- "holds": ratio 0.0167 to 0.0286 (35 to 60 times slower);
- "holds in kind, size changes": ratio above 0.0286 up to 0.10 (10 to 35 times slower), or below 0.0167 (more than 60 times);
- "does not hold": ratio above 0.10.

## Predictions
- C1: the old kernel control reproduces F244's matched numbers within 15 percent in every mem group row (random sib 0.021, hi 0.135; coherent sib 0.43, hi 0.25). (80 percent)
- C2: light alone rates at 32 SMs: random rays 1.2 to 1.6 times the old 1,057 rays/us; coherent rays 1.5 to 2.0 times the old 2,101. (60 percent)
- C3: random rays, mem stream on siblings, light: ratio 0.015 to 0.08, point estimate 0.03 (part of the old collapse was the old kernel's own loads and stores waiting behind the stream). Verdict "holds" 35 percent; "holds in kind, size changes" 55 percent; "does not hold" 10 percent.
- C4: random rays, stream on other TPCs (hi), light: 0.10 to 0.35, point 0.15.
- C5: coherent rays, stream on siblings, light: ratio below the old 0.43 to 0.46 (0.15 to 0.45, point 0.3). (65 percent)
- C6: the coherent order flip (siblings above other TPCs, old 1.7 times) survives with the light kernel at least 1.3 times. (50 percent)
- C7: F243 coherent rows with the light kernel (DRAM streams memcg and dramfew, L2 streams pgfew and pgmany, seqpg): every sibling ratio is below its old value (old 0.42 to 0.44 DRAM, 0.77 L2, 0.43 seqpg). (70 percent)
- C8: F243 random rows with the light kernel stay within 0.5 to 2 times their old values (sib 0.020 to 0.23, hi 0.13 to 0.73), because the node traffic, not the kernel's own, dominates there. (60 percent)
- C9: compute side beside RT: unchanged (0.86 to 0.95 beside random rays, old 0.56 beside coherent siblings within 0.15). (60 percent)
- C10: ALU kernel leaves compute untouched and RT gets about 7 percent faster in every placement for the light kernel too. (55 percent)
- C11: no wrong or unstored record, no fault, no hang. (95 percent)
- C12: sleep 150 us and 800 us rows (old 0.19, 0.73 random sib; 0.48, 0.82 coherent sib): light within 0.7 to 1.3 times the old. (50 percent)
