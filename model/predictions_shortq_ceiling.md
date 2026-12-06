# Predictions: short query ceiling of one TPC's RT unit (2026-12-06, triton, GPU 1, RTX 6000 Ada; written before any build or run of this task)

Setup: the nothing-stored (checksum only) loop kernel of TPCFast_1/sum.py (OptiX group copy, check_seq, --sumonly, 255 rounds of K 32, 96 registers), blocks on chosen SMs by --sm-set (142 blocks, block b on SM 2b below 71, then 2(b-71)+1; the filter stops the run if a block lands elsewhere). Scenes: miss rays on 1, 2, 4 triangles (par:N:s) and one hit ray (tri1). Every ray of every running block compared with OptiX. Prior numbers on this chip (F584, checksum kernel, 20 warps): 4 triangle miss one SM 112.6 rays/us, sibling 2.00 (so 225 per TPC), two TPCs 2.00.
Limit I know of now: 96 registers x 32 lanes x 21 warps = 64,512 of 65,536 registers, so 21 warps is the most one block per SM can hold; more warps per SM would need a kernel with fewer registers (a new kernel, not done here). The "more warps" column is therefore 1 to 21.

## Predictions (chance in brackets)
- Q1: one SM, miss 4 triangles, rate against warps: within 5 percent of its 20 warp value from 13 warps up, 1 warp below 25 percent of it. (55)
- Q2: 21 warps equal to 20 warps within 3 percent. (70)
- Q3: sibling pair per TPC, 4 triangle miss: 215 to 235 rays/us again (2.00 of one SM). (75)
- Q4: miss on 1 and 2 triangles: pair rate per TPC higher than 4 triangles by 3 to 25 percent (about 0.16 ns per triangle from the 4 to 16 triangle difference of F584), so the ceiling is 230 to 275 rays/us per TPC for 1 triangle. If the pair gain is under 3 percent the ceiling is about 225, a per ray cost independent of triangles. (50)
- Q5: one SM at 1 triangle is still about 110 to 125 rays/us (the SM side holds it, as F646); pair over one SM at 1 triangle 1.9 to 2.1. (50)
- Q6: hit ray (tri1, one triangle): within 15 percent of the 1 triangle miss, one SM and pair. (50)
- Q7: scaling over TPCs (both SMs of n TPCs, 20 warps): per TPC rate at n = 2, 4, 8, 16, 35 within 5 percent of one TPC after correcting for clock; at 71 TPCs (all 142 SMs) at least 0.85 of one TPC. Where it stops: nothing below 71 TPCs. (55) Alternative that would break Q7: an L2, power or clock limit, shown by the clock median falling more than 8 percent from 1 TPC to 71 TPCs.
- Q8: SM clock median during 71 TPC runs below the 1 TPC run by 0 to 8 percent (F585: 2,505 to 2,685 MHz range). (55)
- Q9: one SM per TPC (SM 2k only) at n TPCs: per SM rate equal to one SM within 5 percent for every n. (60)
- Q10: 0 wrong rays, no fault or hang in every run. (90)

## Decision rules fixed now
- "Scales" at n TPCs: per TPC rate within 5 percent of the n = 1 value; "stops scaling" at the first n below 0.9 of it, and the clock ratio reported next to it so a clock effect is not read as a unit limit.
- "Ceiling of the unit" is stated only for the setting where adding warps (to 21) and adding the sibling no longer raise the rate; if the pair is still 2.00 of one SM the unit's ceiling is "above 2x the one SM rate", a lower bound, not a number.
- Stop at the first wrong ray, fault or hang. Smallest launch first (1 warp, 1 SM), then up. Stage 0 gate for every stage 1 build; never run a host binary directly.
