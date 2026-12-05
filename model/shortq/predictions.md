# What limits one SM to about 42 rays per microsecond on short queries: predictions (2026-12-05, tethys, RTX 4090 GPU 1; written before any run of this task)
Kernel of F641 (persistent loop, OptiX group copy, check_seq), one block on one SM. Base build stores 14 words per ray (one 4 byte store instruction each, one record per lane, 384 bytes apart).
Variants, all existing build options with the same traversal group: 4 stored words (--lean-st); 4 stored words and L1 allocating ray loads (--lean); one coalesced 16 byte record per ray (--coal).
Sweeps: warps per SM 1, 2, 4, 8, 13, 20; active lanes per warp 8, 16, 32; rays per lane 64, 256, 1024; query length par:N:s, N = 1, 4, 8, 16 (miss), and a one triangle hit.
Known: F264 ran a loop build with a 16 byte record at about 96 rays per microsecond per SM (13 warps), and noted the 56 byte record build as memory bound.
- Q1: base: query length 1 to 16 changes the rate by less than 5 percent. (85 percent)
- Q2: base: the rate stops rising (within 5 percent) at 8 warps or fewer. (60 percent)
- Q3: base: rays per lane 64 to 1024 changes the rate by less than 5 percent. (80 percent)
- Q4: --coal at 20 warps gives at least 1.5 times the base rate: the limit is the kernel's own stores, not TTUGO or TTULD. (75 percent)
- Q5: --lean-st gives at least 1.3 times the base rate. (65 percent)
- Q6: base at 8 active lanes gives at least 0.7 times the rays per microsecond of 32 lanes (so the limit is per ray, not per TTUGO). (50 percent)
- Q7: every ray of every run equals OptiX. (90 percent)

## Added after the first sweep (2026-12-05; written before these builds ran)
Seen: 43 rays per microsecond with the 56 byte record, 73 to 77 with 4 stored words, 105 with one 16 byte record; the LSU data pipe is busiest in the last. Question: does 105 move when the kernel's loads are also cut?
Three more existing build options with --coal: L1 allocating ray loads (--lean-ld); constants kept in registers (--hoist, 96 registers); both. 13 and 20 warps, par:16:s and tri1.
- Q9: at least one of the three gives 1.15 times the 105 or more at 20 warps (so 105 is still the kernel's limit). (65 percent)
- Q10: none gives more than 250 rays per microsecond. (80 percent)
