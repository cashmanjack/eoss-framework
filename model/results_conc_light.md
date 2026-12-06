# F229 and F243 rerun with the light kernel (F654 to F656) (2026-12-06, tethys, RTX 4090 GPU 1)
Predictions: predictions_conc_light.md (committed first, 71ef596). Runner ttu/bench/Conc_6 (conc6.py, tables.py); raw notes/tethys/conc6/{light,old}. 952 runs (every run: every record of the last launch against OptiX), 0 wrong, 0 unstored, no fault, no hang.
Every stage 1 build went through stagegate.suite (every stage 0 case: tiny launches and every arm with its compute kernel); check_seq ALL PASS on every build. A smoke run (light, one arm, both scenes) was read before the matrix: random sibling ratio 0.016, coherent 0.42.
Workload: our checked TTU traversal kernel on 32 SMs (blocks on SMs 0, 2, ..., 62, 20 warps per block, 96 records per lane), random rays on a 100,000 triangle soup (soup100000) and one coherent ray on one triangle (tri1), beside a plain compute kernel on the 32 sibling SMs (sib: 4 blocks per SM) or on SMs 64 to 127 (hi, other TPCs: 2 per SM), same 128 compute blocks. Ratios = RT rate beside the stream over RT alone, per launch, alone launches matched on the SM clock within 1 percent (model/conc3_analyze.py, as F244). 3 repetitions, an alone run before every arm.
Old kernel = Conc_1's lean build (regs 72, 4 stores per ray, a new 32 byte ray record per ray). Light kernel = F643/F644's (regs 96, constants loaded once, one 16 byte record per ray). Old column here = the raw files of 2026-11-17/18 (notes/conc3/raw, notes/conc1) analysed again with the same script.
SM clock: the arms ran at 2,730 MHz, alone launches mostly at 2,520 (a few at 2,730); the matched ratios account for this, the pooled numbers (F229's way) do not (about 7.5 percent higher).

## Does F229's 45 times hold? No as a number; the collapse holds and is larger with the light kernel
Random rays, 1 GB mem stream (plain loads), siblings, clock matched: old 0.021 (47 times slower), light 0.014 to 0.015 (67 to 71 times slower); F229's pooled way: old 0.022 (45 times), light 0.016 (62 times).
The absolute rate under the stream does not change: 23.4 rays/us (old) and 24.0 rays/us (light) on 32 SMs, while the alone rate rises from 1,051 to 1,546 rays/us. So the ratio fell only because the light kernel is faster alone. The slowdown is a limit of the memory side, not of the kernel's own loads and stores.
Against my rule (written before): ratio below 0.0167 = "holds in kind, size changes (more than 60 times)". Paper wording that holds for both kernels: random rays beside a DRAM stream on the sibling SMs run at 24 rays/us on 32 SMs, 45 to 70 times slower than alone depending on the kernel's alone speed.
Control: the old kernel rerun today reproduces the November numbers (random sib 0.021 against 0.021, hi 0.135 against 0.135, coherent sib 0.444 against 0.439, hi 0.265 against 0.258; every row of the mem group within 7 percent).

## Alone rates, 32 SMs (rays/us): random old 1,057 light 1,532 (1.45 times); coherent old 2,101 light 3,863 (1.84 times)

## F229 mem group (F244 clock matched), old next to new. Columns: ratio against alone, matched. sib = siblings, hi = other TPCs
| stream (sib / hi) | random sib old | random sib new | random hi old | random hi new | coherent sib old | coherent sib new | coherent hi old | coherent hi new |
|---|---|---|---|---|---|---|---|---|
| mem1 | 0.021 | 0.014 | 0.136 | 0.097 | 0.439 | 0.385 | 0.258 | 0.233 |
| mem2 | 0.021 | 0.015 | 0.135 | 0.096 | 0.434 | 0.384 | 0.244 | 0.234 |
| mem4 | 0.021 | 0.014 | 0.134 | 0.095 | 0.431 | 0.375 | 0.249 | 0.228 |
| mem4_d150 | 0.192 | 0.211 | 0.257 | 0.277 | 0.484 | 0.422 | 0.333 | 0.396 |
| mem4_d800 | 0.726 | 0.739 | 0.792 | 0.744 | 0.820 | 0.783 | 0.803 | 0.717 |
| memcg1 | 0.021 | 0.015 | 0.134 | 0.097 | 0.432 | 0.379 | 0.259 | 0.233 |
| memcg2 | 0.021 | 0.015 | 0.135 | 0.097 | 0.426 | 0.371 | 0.255 | 0.228 |
| memcg4 | 0.020 | 0.014 | 0.134 | 0.094 | 0.417 | 0.361 | 0.249 | 0.221 |
| memcg4_d150 | 0.191 | 0.211 | 0.257 | 0.287 | 0.472 | 0.397 | 0.330 | 0.397 |
| memcg4_d800 | 0.723 | 0.735 | 0.784 | 0.850 | 0.797 | 0.795 | 0.802 | 0.718 |
| memseq1 | 0.697 | 0.515 | 0.466 | 0.558 | 0.859 | 0.975 | 0.589 | 0.897 |
| memseq4 | 0.154 | 0.113 | 0.480 | 0.539 | 0.383 | 0.330 | 0.592 | 0.844 |

(memseq4 sib pairs with memseq2 hi in the original design; only the 1 block row is a pair. d150 and d800 = sleep 150 and 800 microseconds per iteration, sib 4 blocks per SM, hi 2 per SM; arms with a "-" were run on one placement only.)

## F229 main table (pooled, F229's way, 3 repetitions light, 5 old), RT against RT alone; compute against compute alone in brackets
| config | random old | random light | coherent old | coherent light |
|---|---|---|---|---|
| hi alu | 1.077 (0.998) | 1.076 (0.999) | 1.070 (0.999) | 1.076 (1.001) |
| sib alu | 1.080 (0.999) | 1.065 (0.999) | 1.071 (0.999) | 1.076 (1.000) |
| split alu (64 RT blocks, 1.035 against 64 alone) | 1.063 (0.997) | 1.035 (0.996) | 1.069 (0.999) | 1.046 (0.998) |
| hi l1 | 0.721 (0.626) | 0.588 (0.615) | 0.764 (0.680) | 0.975 (0.665) |
| sib l1 | 0.370 (0.586) | 0.266 (0.577) | 0.835 (0.547) | 0.910 (0.514) |
| split l1 | 0.494 (0.573) | 0.236 (0.593) | 0.796 (0.522) | 0.772 (0.488) |
| hi mem | 0.147 (0.863) | 0.101 (0.887) | 0.277 (0.748) | 0.248 (0.732) |
| sib mem | 0.022 (0.946) | 0.016 (0.961) | 0.464 (0.564) | 0.407 (0.529) |
| split mem | 0.022 (0.950) | 0.010 (0.965) | 0.385 (0.654) | 0.226 (0.590) |
Light alone rays/us: 32 SMs 1,546 random, 3,863 coherent; 64 SMs 2,334 and 7,445 (old 1,080 and 2,085).
In this table the light "sib l1" coherent number (0.910) and "hi l1" (0.975): the L1 kernel hardly slows light coherent rays, against 0.76 to 0.84 for the old kernel.

## F243 page streams (random and coherent rows), old next to new, sib 4 blocks per SM, hi 2 per SM, clock matched
| stream (sib / hi) | random sib old | random sib new | random hi old | random hi new | coherent sib old | coherent sib new | coherent hi old | coherent hi new |
|---|---|---|---|---|---|---|---|---|
| dramfew4 | 0.023 | 0.016 | 0.141 | 0.103 | 0.440 | 0.383 | 0.273 | 0.245 |
| memcg4 | 0.020 | 0.014 | 0.134 | 0.096 | 0.418 | 0.360 | 0.261 | 0.228 |
| pgfar4 | 0.076 | 0.053 | 0.672 | 0.986 | 0.770 | 0.991 | 0.700 | 1.002 |
| pgfew4 | 0.190 | 0.144 | 0.649 | 0.682 | 0.765 | 0.951 | 0.691 | 0.913 |
| pgfew4_d150 | 0.922 | 0.924 | 0.928 | 0.962 | 0.909 | 0.996 | 0.913 | 0.983 |
| pgmany4 | 0.076 | 0.054 | 0.671 | 0.987 | 0.778 | 0.991 | 0.700 | 1.000 |
| pgmany4_d150 | 0.795 | 0.786 | 0.917 | 0.994 | 0.896 | 0.979 | 0.887 | 0.947 |
| seqpg4 | 0.172 | 0.120 | 0.337 | 0.347 | 0.430 | 0.366 | 0.431 | 0.499 |

Control group (odd stride):
| stream (sib / hi) | random sib old | random sib new | random hi old | random hi new | coherent sib old | coherent sib new | coherent hi old | coherent hi new |
|---|---|---|---|---|---|---|---|---|
| pgmany4 | 0.084 | 0.053 | 0.724 | 0.982 | 0.831 | 0.992 | 0.757 | 1.003 |
| pgodd4 | 0.085 | 0.054 | 0.732 | 0.982 | 0.852 | 0.994 | 0.774 | 1.000 |
| pgodd4_d150 | 0.865 | 0.783 | 1.003 | 0.994 | 0.976 | 0.977 | 0.957 | 0.945 |

- Random rows keep their shape: the pages per load effect on siblings is still 2.7 times (pgmany 0.054 against pgfew 0.144; old 2.5 times), DRAM streams still 0.014 to 0.016 (sib) and 0.096 to 0.103 (hi), the throttled streams (d150) give 0.92 and 0.79 as before.
- Coherent rows with L2 streams change: old 0.765 to 0.778 (sib) and 0.691 to 0.700 (hi) become 0.95 to 0.99 and 0.91 to 1.00. So the old coherent loss beside L2 streams was the heavy kernel's own loads and stores, not the traversal unit. Beside DRAM streams (memcg, dramfew, mem) coherent rays still lose (sib 0.36 to 0.38, hi 0.22 to 0.25) and the siblings stay above the other TPCs, 1.6 times (old 1.7).
- Other TPCs, random rays, L2 streams: old 0.65 to 0.73, light 0.99 for pgmany, pgfar and pgodd but 0.68 for pgfew (old: no difference between the L2 streams on other TPCs). pgfew is the stream with 2 pages per load that keeps 4 MB hot in L2; why only that one still slows other TPCs is not tested.
- F243's statement that a DRAM stream costs more than any L2 stream at the same line rate holds (0.014 to 0.016 against 0.054 to 0.144 on siblings).

## Compute side
Beside random rays unchanged (sib mem 0.961 against 0.945 old control, hi mem 0.889 against 0.866); beside coherent rays sib mem 0.527 against 0.564, hi mem 0.737 against 0.750.

## Limits
One chip, one GPU run order; the stream kernels are the same as in November (no change). Light kernel at 20 warps, 96 records per lane, regs 96 (one block per SM). The sibling SM's compute blocks are the only compute load; no light run with RT on both SMs of a TPC (that is F644). Clock sampled by NVML as in F244.

## Predictions (committed first)
Held: C1 (control within 15 percent), C2 (1.45 and 1.84 times), C5 (coherent sib 0.375 to 0.385), C6 (flip 1.65 times), C8, C9, C10 (ALU 1.065 to 1.076), C11, C12. C3 held as a verdict ("holds in kind, size changes", my 55 percent bucket) but missed in size: point estimate 0.03, range 0.015 to 0.08, result 0.014 to 0.015. Missed: C4 (hi 0.095 to 0.097, range 0.10 to 0.35, barely), C7 (coherent L2 stream rows went UP, 0.95 to 0.99, not below the old 0.77; DRAM and seqpg rows went down as predicted).
