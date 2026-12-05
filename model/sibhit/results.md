# Why identical misses gave 1.02 and identical hits 1.30: not the hit (2026-12-05, tethys, RTX 4090 GPU 1; F641)
Predictions: predictions.md (committed first). Runner ttu/bench/Sus_2. Raw (not in git): notes/tethys/sus2.
Persistent loop kernel of F540 (OptiX group copy, check_seq), 20 warps per SM, 64 rays per lane, 40,960 rays per SM, identical rays within a variant. Median of 3. Every ray equals OptiX. Stage gate before stage 1. No fault or hang.
Pair rate = rays per time in units of one SM. "Sibling" = the two SMs of a TPC; "two TPCs" = one SM on each of two.

| variant | scene, size | ray | hit path | sessions per ray | one SM, rays per µs | sibling | two TPCs |
|---|---|---|---|---|---|---|---|
| F540 anchor | par:256, 256 triangles | miss | none | 1 | 13.3 | 1.01 | 1.99 |
| F540 anchor | soup, 200,000 triangles | hit | committed in the unit | 1 | 42.2 | 1.29 | 2.00 |
| miss | 64 layers | enters every box, hits nothing | none | 1 | 42.1 | 1.30 | 2.00 |
| last | 64 layers | same boxes, hits the farthest | committed in the unit | 1 | 42.0 | 1.30 | 2.01 |
| first | 64 layers | hits the nearest | committed in the unit | 1 | 42.5 | 1.29 | 1.99 |
| last, terminate on first hit | 64 layers | farthest | terminate | 1 | 42.0 | 1.30 | 2.01 |
| first, terminate on first hit | 64 layers | nearest | terminate | 1 | 45.1 | 1.22 | 1.88 |
| miss, non opaque | 64 layers | miss | none | 1 | 43.8 | 1.25 | 1.93 |
| last, non opaque | 64 layers | farthest | returned to the kernel | 1 | 42.1 | 1.30 | 2.00 |
| first, non opaque | 64 layers | nearest | returned, committed by tmax, resumed | 2 | 38.9 | 1.32 | 2.00 |

## Query length (miss rays only)
| par:N, triangles | 4 | 16 | 64 | 256 |
|---|---|---|---|---|
| one SM, rays per µs | 42.5 | 42.3 | 42.2 | 13.3 |
| sibling | 1.29 | 1.30 | 1.13 | 1.01 |
| two TPCs | 2.00 | 2.00 | 2.00 | 1.99 |
(256 was run twice: 1.01 both times, one repetition 1.06.)

## What it says
- Hit or miss does not set the sibling rate. On one scene they give 1.30 and 1.30. The premise "a hit makes siblings slower together" is not supported: in F540 the miss case was the MORE limited one, and its scene (256 triangles on the ray) is why.
- No hit path variant moves the sibling rate below 1.22.
- It falls with the number of triangles on a miss ray: 1.30 (16), 1.13 (64), 1.01 (256).
- One SM alone does about 42 rays per µs for every short query, whatever its work. Something per SM other than the traversal work sets that (not identified: the unit's cost per session, or this kernel's own loads and stores). So 1.30 is a ratio of two limits and not a property of hits.
- A reading that fits, not tested: the two siblings share a capacity that shrinks with traversal work (about 55 rays per µs for short queries, 48 at 64 triangles, 13 at 256).

## Note added 2026-12-05 (F643, model/shortq/results.md)
The 42 rays per microsecond is set by this kernel's own 56 byte store per ray (one 16 byte record gives about 105). The short query pair ratios here are therefore ratios of a kernel limit, not of the traversal unit.

## Limits
"Returned and never committed" was not run: the existing loop kernel always commits. Triangle tests per ray were not counted; N is the scene's triangle count. The 64 layer scene's tree was not dumped. One GPU.

## Predictions
Held: S1, S2, S8, L1, L2. MISSED: S3 (miss is 1.30, not at most 1.15), S4 (first equals miss), S6 (returned hits are not 0.15 higher: 1.30 and 1.32), S7 (first with terminate 1.88, miss non opaque 1.93). S5 half (last held; first 1.22 against 1.29).
