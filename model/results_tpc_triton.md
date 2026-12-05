# Light kernel TPC pairs and per node cost on triton (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1; F584, F585)

Predictions: predictions_tpc_triton.md. Runner ttu/bench/TPCFast_2 (tethys's TPCFast_1 kernels, 72 blocks for 142 SMs). Raw (not in git): notes/tpcfast_triton. Persistent loop kernel, OptiX group copy (check_seq), 20 warps per SM, one block per SM, medians of 3.
Stage gate before every stage 1 build. Every ray of every running block equals OptiX. No fault, no hang.
One warp first, hit ray (tri1) and miss ray (par:1024:s), all three kernels: hit, primitive, t and session count equal OptiX. u, v and session cycles NOT compared (these loop kernels do not record them).
old = 56 B stored per ray. fast = one 16 B record per ray, fewer loads (--coal --hoist --lean-ld), a new record per ray. same = fast, each lane reuses its record.

## F584. Miss rays on N parallel triangles; pair columns in units of one SM of the same kernel; rates in rays/us
| rays (workload) | old: one SM rays/us | old: sibling | fast: one SM rays/us | fast: sibling | old pair rays/us | fast pair rays/us | two TPCs (old, fast) |
|---|---|---|---|---|---|---|---|
| miss, 4 triangles | 42.1 | 1.30 | 110.0 | 2.00 | 55 | 220 | 1.99, 2.00 |
| miss, 16 triangles | 42.0 | 1.30 | 117.3 | 1.33 | 55 | 156 | 2.00, 1.87 |
| miss, 64 triangles | 41.8 | 1.13 | 47.5 | 1.01 | 47 | 48 | 2.00, 2.00 |
| miss, 256 triangles | 13.1 | 1.02 | 13.4 | 1.00 | 13 | 13 | 1.98, 2.00 |

same kernel (one SM rays/us, sibling, two TPCs): 111.7, 2.00, 2.00; 111.6, 1.42, 2.00; 48.0, 1.00, 2.00; 13.4, 1.00, 2.14.
Nothing stored per ray (--sumonly, 255 rounds): 4 triangles 112.6, sibling 2.00, two TPCs 2.00; 16 triangles 112.6, 1.41, 2.00. Variant check of that build: one warp, tri1 and par:1024:s, equal to OptiX.

- **The 4 triangle miss reaches 2.00 on this chip.** Two sibling SMs do twice one SM, about 220 rays/us per TPC. The unit's own short query ceiling is not reached.
- 16 triangles: 1.33 to 1.42, a pair near 156 to 167 rays/us. 64 and 256 triangles: a pair is one SM.
- Matches tethys F644 (RTX 4090: 2.00, 1.42, 1.01, 1.00). Differences: 16 triangle fast (new record) 1.33 with two TPCs 1.87 here (4090: 1.42, 2.01), not examined.

## F585. Random miss rays on the F538 soup (100,000 triangles), one SM, 20 warps, fast kernel
SM clock read as tethys did: nvidia-smi samples every 20 ms while the GPU is busy (not read inside the kernel). Median 2,685 MHz, range 2,505 to 2,685, 197 samples. Cycles use the median; at 2,505 they are 7 percent lower.

| rays | rays/us | cycles per ray per SM | nodes per ray (CPU count) | cycles per node entered |
|---|---|---|---|---|
| 81,920 distinct rays | 46.9 (46.7 to 47.0) | 57.2 | 21.09 (leaf slots 1.48) | 2.7 (2.5 at 2,505) |
| 640 distinct rays reused | 38.4 (38.3 to 39.5) | 70.0 | 20.96 (leaf slots 1.56) | 3.3 (3.1 at 2,505) |

- **Cost table row for random rays on this chip: about 2.7 cycles per node entered per SM (2.5 to 2.7 by clock), in place of 5.5 (F538).** The nodes include the leaf and triangle work, as in F538.
- F538 was measured on this chip (triton, results_cost3.md: 32 warps, one query per lane, 111 cycles per ray); tethys's F645 text calls it a 4090 number.
- This is the price at one SM's rate with this kernel. It is an upper bound on the unit's own cost if the kernel still limits.

## Predictions
Held: P1, P2, P3, P4, P6, P7, N1, N2, N3. Missed: P5 (two TPCs 1.87 on 16 triangle fast, 2.14 on 256 same).
