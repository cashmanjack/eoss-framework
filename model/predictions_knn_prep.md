# Why our Porto setup and upload time rose from 1.4 to 6.7 ms (2026-12-05, triton, RTX 6000 Ada, GPU 1, K 16, written before any timer or run)

Seen in the raw files: F565 ours 1.44 ms on Porto (1M points, 65,536 queries, 11 rounds), F568 6.70; both OptiX programs 5.44 in every run. Uniform (262,144) ours is 3.6 to 3.9 in both.
- C1: it is not our CPU register image loop: that loop is under 1.5 ms of the 6.7.
- C2: about 0.4 to 0.5 ms per round is paid by the first GPU operation (copy, memset or synchronize) after the tree build and table, whatever that operation is: work the driver left over from the build
  (freeing the temporary buffer is my first suspect). F565's 59 ms CPU table ran in that gap and hid it.
- C3: so it is shared with the two OptiX programs (their 5.44 is the same thing) and is not ours alone. If it is a buffer allocation or free per round, removing it saves 3 to 5 ms on Porto and the same
  change would apply to all three.

## Diagnosis (same day, from timers added after the above; one session each)
Porto, per round: the first copy above about 64 KB after the tree build costs about 0.8 to 0.9 ms whatever its size; copies of 49 KB and less cost about 0.005 ms. A synchronize or a different order only moves the cost
between calls; page locked buffers do not remove it. C1 held. C2 was wrong in its wording (it is not any first GPU operation: kernels and small copies do not pay) and its suspect (a free) is not tested. Uniform does not
show it. Why the driver or hardware does this is not known.

## Fix and predictions (written before the code of the fix)
Per round, build what we upload on the GPU: the queries are copied to the device once per search; a plain CUDA kernel writes the per lane register image from them and the active ids; the active ids and the queries are
copied in pieces of at most 64 KB. The two OptiX programs get the same: rays gathered on the GPU, same pieces. Porto, ms:
- F1: our other host work 7.0 to 1.0 to 2.5. If the cost moves to the status download instead, downloads rise from 0.62 to above 2 (I predict they stay under 1.5).
- F2: our total 27 to 31.
- F3: programs' other host work 5.8 to 1.0 to 3.0; totals: program 32 to 37, register heap 29 to 33.
- F4: 0 wrong everywhere; our register image on the GPU equals the CPU's byte for byte; search launches within 8 percent.
- F5: ours stays lowest on Porto, by under 10 percent.
