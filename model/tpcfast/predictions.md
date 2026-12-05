# TPC pairs with the light kernel, and saturated costs rerun: predictions (2026-12-05, tethys, RTX 4090 GPU 1; written before any run of these tasks)

## Task 2: sibling pairs with F643's fastest kernel
Old kernel: F641's loop kernel (56 B stored per ray, a new record per ray). Fast kernel: --coal --hoist --lean-ld (one 16 B record per ray, fewer loads), in two forms:
"same" (each lane reuses its record, identical ray cases only; this is F643's 123 rays/us build) and "new" (a new record per ray; needed for divergent rays).
One block of 20 warps per SM; one SM, two sibling SMs (0, 1), two TPCs (0, 2). New in build_patch: --coal with --smfilter (harness instructions only; the traversal group is unchanged).
- T1: old kernel repeats F641 and F614 within 0.08: sibling 1.29 to 1.30 on 4 and 16 triangle miss and on both hit cases, 1.13 on 64, 1.01 on 256, about 1.05 on s = 1. (85 percent)
- T2: fast "same", one SM, 4 and 16 triangle miss rays: 105 to 135 rays/us (F643). (80 percent)
- T3: fast, sibling pair on 4 and 16 triangle miss and on the hit cases: below 1.8 times one SM. (65 percent)
- T4: fast, same cases: sibling ratio below the old kernel's 1.30 (the faster SM meets the shared limit sooner). (50 percent)
- T5: fast, 256 triangles: sibling 0.95 to 1.10. (85 percent)
- T6: two TPCs at least 1.9 in every case. (85 percent)
- T7: s = 1: the fast kernel changes one SM's rate by less than 20 percent and the sibling ratio stays 1.0 to 1.15. (60 percent)
- T8: every ray equals OptiX. (90 percent)

## Task 3: saturated costs with the fast kernel, one SM, 20 warps
Triangle: miss rays on N parallel triangles (identical rays), slope of cycles per ray per SM over N = 128 to 1024 (below about 64 the kernel's own floor hides the unit).
Random rays: independent miss rays on the F538 soup (100,000 triangles), cycles per ray per SM over nodes entered per ray (CPU count).
- C1: triangle slope 0.55 to 0.75 cycles (F194 0.67, F531 0.56). (70 percent)
- C2: random rays: 4.5 to 6.5 cycles per node entered (F538, 4090: 5.53). (55 percent)
The identical ray node price (0.56) is not rerun: its chains give at most 16 nodes, about 9 cycles per ray, under the loop kernel's floor of about 20.
The leaf slot price of F625 (10 to 12) is not rerun: it needs candidates returned to the kernel, which this triangle loop kernel does not do.

## Task 4: nothing stored per ray (written before any run of this build; check_seq passed)
New build option --sumonly on the "same" kernel: per ray only the OR and AND of the three result words are accumulated; one 16 B record per lane after 255 rounds
(the OR words, and OR ^ AND, which must be 0: every round gave the same words). One SM at 8, 13, 20 warps; miss rays on 4 and 16 triangles, one hit; then the sibling and two TPC pairs at 20 warps.
- U1: one SM, 20 warps: 125 to 200 rays/us (the 16 B store of every ray cost something; ray loads and loop remain). (60 percent)
- U2: 4 and 16 triangles within 5 percent. (65 percent)
- U3: 13 and 20 warps within 5 percent. (70 percent)
- U4: no run above 250 rays/us. (80 percent)
- U5: sibling pair below 1.8. (60 percent)
- U6: every record equals OptiX and has OR ^ AND = 0. (85 percent)

## Added after the one launch check (about 113 rays/us on one SM with the filter; written before this build ran)
The same --sumonly kernel without --smfilter (one block, one SM, as F643): U7: 118 to 140 rays/us at 20 warps. (60 percent) U8: 8, 13, 20 warps within 12 percent. (75 percent)
