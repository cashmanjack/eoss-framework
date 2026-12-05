# Why our Porto setup and upload time rose from 1.4 to 6.7 ms (2026-12-05, triton, RTX 6000 Ada, GPU 1, K 16, written before any timer or run)

Seen in the raw files: F565 ours 1.44 ms on Porto (1M points, 65,536 queries, 11 rounds), F568 6.70; both OptiX programs 5.44 in every run. Uniform (262,144) ours is 3.6 to 3.9 in both.
- C1: it is not our CPU register image loop: that loop is under 1.5 ms of the 6.7.
- C2: about 0.4 to 0.5 ms per round is paid by the first GPU operation (copy, memset or synchronize) after the tree build and table, whatever that operation is: work the driver left over from the build
  (freeing the temporary buffer is my first suspect). F565's 59 ms CPU table ran in that gap and hid it.
- C3: so it is shared with the two OptiX programs (their 5.44 is the same thing) and is not ours alone. If it is a buffer allocation or free per round, removing it saves 3 to 5 ms on Porto and the same
  change would apply to all three.
