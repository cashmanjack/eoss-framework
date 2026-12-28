# IAS group ray slots, one word at a time (Task 1 part A) (2026-12-28, triton GPU 1 RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_ias_slots.md (committed first, locally; the push is blocked, see the log). Code: ttu/bench/Cctl_1/ias_variants.py and ias_run.py, check_seq.py (stage 0 twin variants). Raw (private): /dev/shm/iaswv.
Builds: the IAS group (fuse 15, stores 0, 0x40, 0x50, 0x80 and the four predicated, no 0xC0 or 0xD0), one triangle GAS under one identity instance, rays: hit = scene tri1, miss = par:1024:s. One warp, one block, SM 0, GPU idle before every launch, under timeout -k 2 30. Stage gate: every variant's stage 0 twin (the same edit) ran both scenes first and wrote the marker; all 12 variant files and both bases pass check_seq. Each variant: the unchanged build twice, the variant once, all 32 lanes equal, differing result columns against the base listed, then 30 launches of each. Six variants, no fault, no hang.
Edit as F441: one source register of one store set to a constant in the last NOP before TTUOPEN (0x40 words 0, 1, 2 to 0.1, 0.1, -2.0; 0x50 words 0, 1, 2 to 0.1, 0.1, 2.0).

| variant | hit ray (base: hit, t 1.0, u 0.25, v 0.5) | miss scene (base: miss, 0.046 ms) |
|---|---|---|
| 0x40 word 0 (0.1) | u 0.25 to 0.35 | miss, same time |
| 0x40 word 1 (0.1) | u 0.20, v 0.6 | miss, same time |
| 0x40 word 2 (-2.0) | t 1.0 to 2.0 | miss, same time |
| 0x50 word 0 (0.1) | u 0.25 to 0.35 | miss, same time |
| 0x50 word 1 (0.1) | u 0.20, v 0.6 | **hit** (t 0.01, u 0.44, v 0.12), 0.0072 ms |
| 0x50 word 2 (2.0) | t 1.0 to 0.5 | miss, same time |
Launch times of one warp (cuda events, median of 30): hit ray 0.0061 to 0.0064 ms for the base and every variant (within the noise), miss scene 0.0462 to 0.0471 ms except the one variant that became a hit. The warp clock columns of the IAS builds do not hold clock values (register layout), so session cycles could not be read; launch ms stands in for them.

## Reading
- In the IAS group the ray is in 0x40 and 0x50: 0x40 words 0 to 2 are the origin (x and y move u and v, z moves t from 1.0 to 2.0), 0x50 words 0 to 2 the direction (x and y move u and v, z scales t to 0.5, and y at 0.1 turned the miss scene into a hit), the same roles as 0xC0 and 0xD0 have in the GAS group (F441). So the GAS group's 0x40 and 0x50 words 0 to 2 are the ones that carry nothing; the IAS group has no other copy.
## Predictions scored
I1 held (all six ran, lanes agree). I2 held: all six change a hit ray result register (60 percent was my guess; the opposite 30). I3 held (no time change on the miss scene except the variant that turned into a hit). I4: base launch times 0.006 and 0.046 ms (about 115,000 cycles at 2.5 GHz for the miss scene, in line with the GAS 100,000); the cycle ranges could not be checked directly.
## Limits
One GPU and driver, one warp, one constant per word; launch ms instead of cycles. Part B (the shortest closest hit group and the 22.3 cycles per ray of F591) is not run.
