# Predictions: where the 0.85 ms floor of our triangle kernel comes from, and a light kernel (2026-12-07, triton, RTX 6000 Ada GPU 1; written before any build or run of this task)
Context: F720 unit kernel (build_patch --slim --loop 32 --outer 8, 28 warps, 142 blocks, 13 result words stored per ray, ray words from one sector, other inputs broadcast loads, 384 byte record stride)
takes 0.85 to 0.87 ms for 1,017,856 coherent rays on soup 100k, 1M, 8M, against OptiX 0.105 to 0.13 ms. One SM alone needed only about 170 us for the same 7,168 rays per SM at F643's 42 rays/us, so the floor is 5 times worse than one SM's rate.
Workload for every number: soup:N closest hit, rnd and cam rays as in F720, 1,017,856 rays per launch, GPU 1, median of warm launches.
Ablations (all exact against OptiX or stop): A base (F720 build), B 4 stored words + L1 allocating loads (--lean), C one 16 byte record per ray (--coal), D coal with L1 allocating ray loads (--coal --lean-ld), E coal + hoisted constants (--hoist, regs 96), F launch shape (warps 20, 28, 32; rounds 8, 4, 2 with more blocks) on the best build.
- L1. The floor is mostly the kernel's own per ray memory instructions, not the unit: C is at least 2 times faster than A on cam rays (A 0.85 ms, C 0.20 to 0.45 ms). (65 percent)
- L2. The broadcast loads (all lanes and all SMs reading the same record, not L1 allocating) are a hot spot at one L2 slice: D or E is a further 15 to 40 percent faster than C. (45 percent)
- L3. The light kernel on cam rays lands at 0.2 to 0.4 ms, so NOT within 10 percent of OptiX (0.105 to 0.13 ms) on any coherent scene; I say 70 percent that no coherent cell reaches 1.1 times OptiX.
- L4. Random rays: light kernel is within 1.3 times OptiX at 100k and 1M (OptiX 0.35, 0.50) and within 10 percent in at most one of the three random cells (25 percent that any is).
- L5. Launch shape does not move the best build by more than 15 percent (one block per SM at 28 warps is not the limit). (55 percent)
- L6. Exactness: the light kernel equals OptiX bit for bit on hit, t and primitive on every ray, 0 wrong (90 percent).
- L7. Restated software ratios: best software / light kernel on random rays is 3 to 5 times (F720: 2.2 to 2.5 against the old unit kernel); software is NOT faster than the light kernel on any coherent cell (80 percent).
Rule: a missed L1 means the floor has another source (then ncu on the base kernel decides what to test next); I stop and report rather than guess.
