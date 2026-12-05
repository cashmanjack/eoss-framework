# The per round host copy cost, and the three exact kNN versions after removing it (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

Predictions: predictions_knn_prep.md. K 16, ray +x, warm, median of 10. **Uniform**: 262,144 points = queries. **Porto**: 1,000,000 points, first 65,536 as queries, 11 rounds. Raw (private): raw/knnx (e2eprep_*, e2ecopy_*, e2eu_*).

## Cause (as far as measured)
- Ours, Porto, per round: copying the register image and then the active ids to the GPU. In rounds 1 to 6 one of those calls waited 0.8 to 0.9 ms, for 3 MB as for 20 KB. Rounds 7 to 11, all copies 49 KB or less: about 0.005 ms.
- The total (6.7 ms in this phase) did not change when I synchronized between the copies or swapped their order: the wait moved to whichever call came to depend on the larger transfer. Page locked buffers did not remove it (7.8 ms).
- So: the first transfer above about 64 KB after a tree build waits about 0.9 ms. Why the driver or hardware does this is **not known**. Uniform does not show it.
- It is not special to ours: both OptiX programs upload their rays each round and had 5.4 to 5.8 ms in the same phase. What was ours is that we chose to upload per round.
- F565's 1.44 ms: its CPU point table did large transfers earlier in each round. I infer they took this wait inside the 59 ms table phase; not tested.

## Change, applied to all three
The queries are copied to the GPU once per search; a plain CUDA kernel builds what was uploaded per round (our register image; the programs' rays); the active ids and queries go in pieces of at most 64 KB.
Search kernel, traversal group and device programs unchanged. Ours: the GPU image equals the CPU loop's byte for byte (untimed runs). Stage 0, hit and miss variants and first block rerun on the new binary.

## Whole search after the change (ms, session 1 / session 2)
| Porto, 65,536 queries | program | register heap program | ours |
|---|---|---|---|
| point table + extra OptiX launch | 0 | 0 | 1.25 |
| search launches | 13.11 / 13.59 | 9.65 / 9.62 | 4.26 / 4.26 |
| downloads | 0.66 / 0.67 | 0.68 / 0.68 | 0.63 / 0.63 |
| other host work (before: 5.78, 5.78, 7.03) | 0.60 / 0.61 | 0.60 / 0.60 | 0.75 / 0.75 |
| tree builds (before: about 19, 19, 20 to 21) | 19.15 / 19.64 | 21.17 / 21.16 | 23.98 / 23.42 |
| **total** | **33.51 / 34.54** | **32.15 / 32.03** | **30.88 / 30.31** |
| wrong against CPU exact | 0 | 0 | 0 |

| uniform, 262,144 queries | program | register heap program | ours |
|---|---|---|---|
| point table + extra OptiX launch | 0 | 0 | 0.21 |
| search launches | 13.76 / 13.72 | 3.88 / 3.89 | 1.36 / 1.37 |
| downloads | 1.90 / 1.89 | 1.91 / 1.90 | 1.98 / 1.88 |
| other host work (before: 2.5, 2.5, 4.6) | 1.51 / 1.49 | 1.53 / 1.52 | 2.13 / 2.18 |
| tree builds | 2.40 / 2.40 | 2.40 / 2.41 | 2.29 / 2.29 |
| **total** | **19.55 / 19.52** | **9.73 / 9.70** | **7.98 / 7.94** |
| wrong against CPU exact | 0 | 0 | 0 |

## Fastest end to end, host paths equal
- **Uniform 262,144: ours, 18 percent less time than the register heap program (about 1.75 ms; 1.22 times faster).** Ranges do not overlap. 2.4 to 2.5 times faster than the original program.
- **Porto 65,536: ours, by 4 and 5 percent (1.3 and 1.7 ms) over the register heap program.** Ranges overlap in session 1 and not in session 2. 1.09 and 1.14 times faster than the original.
- The uniform gain of ours is mostly not the copy wait: building the image on the GPU removed a CPU loop of about 2.2 ms.

## Open
- Porto tree builds got longer when host work got shorter (ours by about 3 ms, register heap program by about 2, original by under 1). Part of the removed wait seems to reappear there. Not measured. So the phase saving
  (6.3 ms for ours) is not the total saving (about 3 ms). Tree builds are the same OptiX calls in all three, yet differ by up to 5 ms between versions here, which is larger than ours' lead on Porto.

## Predictions scored
C1 HELD. C2 MISSED as worded (kernels and small copies do not wait). C3 shared with the programs HELD; "a buffer allocation or free" not shown. F1: ours 0.75, predicted 1.0 to 2.5, MISSED (lower); downloads HELD.
F2 HELD. F3: host work 0.60, predicted 1.0 to 3.0, MISSED (lower); totals HELD. F4 HELD. F5 HELD.
