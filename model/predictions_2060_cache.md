# Cache_1, Cache_2 and the plain chase on the RTX 2060 Mobile (TU106, SM75): predictions, written 2026-12-14 BEFORE these runs

Machine: Cashman-laptop, RTX 2060 Mobile (30 SMs, 3 MB L2, 192 bit GDDR6, 80 W cap), driver 595.112.07, CUDA 12.8. Disclosure: the only timings taken so far are the placement probes (probe_smid, probe_placement: Ada rule held, 0 mismatches over 11 launches). No latency of any kind has been measured on this GPU.

Basis: Ada (F202, F203) and Blackwell (F403) as the null hypothesis, adjusted by what is public about Turing: a 96 KB L1/shared block per SM (so L1 at most 64 KB when no shared memory is used, against 128 KB on Ada), and a much smaller L2 (3 MB). Turing literature values (Jia et al. 2019, T4: L1 about 32 cycles, L2 about 190 cycles) are from memory and NOT checked against the paper; they only widen the ranges. All values are SM cycles (clock64). The SM clock is not locked (no sudo); NVML clock, power and temperature are logged on every run.

1. L1 hit (chase 16 KB, .ca): 32 cycles, range 25 to 45. p = 0.7.
2. l1sect: sector 32 bytes (miss fraction = stride / 32 up to 32 in sequential order). p = 0.75.
3. l1cap (stride 128, sequential, no shared memory): knee between 40 and 72 KB (central 56 KB, effective L1 64 KB with a soft edge). p = 0.55. Tag line 128 bytes (knee at stride 32 and 64 within 10 percent of stride 128). p = 0.55.
4. L2 hit (chase 1 MB .ca, 16 KB .cg, l2lat median): 210 cycles, range 170 to 300. p = 0.6. Lower than Ada (290) because the L2 is small and close. One latency mode (95 percent of lines within 15 percent of the median). p = 0.5.
5. L2 ramp: flat L2 hit up to 0.75 times the L2 size (2.25 MB), at the DRAM value by 1.5 times (4.5 MB). p = 0.55. The ramp starts earlier as a fraction of L2 than on Ada (0.94 on the 5090), because a 3 MB L2 has fewer ways per set and hashing conflicts matter more. p = 0.5.
6. DRAM (chase 64 MB .ca, and cold mode with a 32 MB flush): 500 cycles, range 380 to 700. p = 0.55. Cold equals the 64 MB value within 15 percent. p = 0.6.
7. A 32 MB flush (10.7 times the L2) leaves no L2 hit: cold 64 KB within 15 percent of the DRAM value. p = 0.8.
8. Clocks: the SM clock under these one thread loads stays within 10 percent across a run (light load, no thermal limit). p = 0.6.

Reading rules: a range or value holds when the measurement is inside it; the knee is the footprint where latency is halfway between the L1 and L2 values.
Safety: plain CUDA only, no TTU instruction, nvidia-smi compute process list empty before every process, timeout -k 2 60, smallest first.
