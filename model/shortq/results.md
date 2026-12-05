# What limits one SM to about 42 rays per microsecond on short queries (2026-12-05, tethys, RTX 4090 GPU 1; F643)
Predictions: predictions.md. Runner ttu/bench/ShortQ_1. Raw (not in git): notes/tethys/shortq. Persistent loop kernel (OptiX group copy, check_seq), one block on one SM,
miss rays on 16 parallel triangles unless said, SM clock 2.52 GHz (ncu). Median of 3. Every ray equals OptiX. Stage gate before stage 1. No fault or hang.

**It is the kernel's own memory instructions, not TTUGO, TTULD or the traversal work.**

Rays per microsecond on one SM, by what the kernel stores and loads per ray (same traversal group in every row). TTUGO and TTULD are warp instructions per microsecond at 20 warps.

| kernel | 1 warp | 2 | 4 | 8 | 13 | 20 | 28 | TTUGO / µs | TTULD / µs |
|---|---|---|---|---|---|---|---|---|---|
| 14 words stored, 56 B (F641's) | 19.5 | 27.4 | 40.7 | 43.4 | 40.4 | 42.6 | 42.3 | 1.33 | 8.0 |
| 4 words stored | | | | | | 72.8 | | 2.28 | 13.7 |
| 4 words, L1 allocating ray loads | 20.9 | 41.2 | 65.7 | 76.4 | 74.8 | 76.4 | 76.6 | 2.39 | 14.3 |
| one 16 B record per ray | 25.3 | 50.3 | 82.1 | 106.2 | 105.6 | 105.3 | 107.4 | 3.29 | 19.7 |
| 16 B, L1 ray loads | | | | | 112.2 | 118.3 | | 3.70 | 22.2 |
| 16 B, constants kept in registers | | | | | 97.1 | 104.6 | | 3.27 | 19.6 |
| 16 B, both | | | | | 119.3 | 122.8 | | 3.84 | 23.0 |

- Query length: 1, 4, 8, 16 triangles and a one triangle hit give 43.3 to 43.4 (56 B kernel) and 104 to 108 (16 B kernel).
- Active lanes per warp 8, 16, 32 (56 B kernel, same record): 39.3, 40.7, 42.6. With 4 words and L1 loads: 79.9, 79.3, 76.4. So TTUGO per microsecond varies 4 times (up to 10.0, TTULD up to 60) at the same ray rate: the limit counts rays, not instructions into or out of the unit.
- Rays per lane 64, 256, 1024: unchanged.
- A new record per ray or the same record reused: 43.3 and 42.6.
- Counters (one profiled launch each), L1 load and store data pipe wavefronts per ray: 56 B 39.5, 4 words 27.8, 4 words and L1 loads 27.1, 16 B 22.2. L2 write sectors per ray 14, 4, 4, 0.5.

## What it does not show
The traversal unit's own short query rate is not found: the best kernel (122.8, about 650 cycles per TTUGO) is still a loop with its own loads and stores. So at least 123 rays per microsecond per SM.
Which memory resource binds in each row was not separated.
This matters for F540, F614 and F641: their short query sibling ratios (about 1.30) were measured with the 56 B kernel, which is limited by its own stores. The pair was not rerun with a lighter kernel.

## Predictions
Held: Q1 to Q7, Q9 (1.16 times, barely), Q10.
