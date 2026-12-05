# kNN made exact, and timed end to end (2026-12-05, triton, written before any build or run)

~/knn is our own program (F128). Inputs: uniform 262,144 (queries = points, r0 0.0125) and Porto 1M with its first 65,536 points as queries (r0 4.29e-6). K 16. GPU 1.

## Task 1: ~/knn as written, through its own host driver
- A1: with no source change (only an AABB kernel file added, because the sources alone do not link) it stops before round 1 on both inputs (CUDA not initialised before OptiX).
- A2: reading the source (not a prediction): the driver fills the heaps once, never resets them, indexes them by launch slot and never copies them back.
- A3: with the three fixes it needs to run and nothing else, wrong against CPU exact is the same as measured before: 262,138 of 262,144 and 44,763 of 65,536 (within 1 percent).

## Task 2: stop only when 16 were offered and the 16th distance is within the radius
- B1: 0 wrong against CPU for the program, the register heap program and ours, on both inputs.
- B2: rounds 3 (uniform) and 11 (Porto), as before.

## Task 3: whole search, warm, median of 10, in milliseconds
- C1: without tree builds, uniform: program 15 to 40, register heap 8 to 30, ours 15 to 60. Ours is not faster than the register heap program.
- C2: without tree builds, Porto: program 12 to 40, register heap 10 to 35, ours 80 to 400 (the CPU point table over 1M records in each of 11 rounds). Ours is at least 3 times slower than both.
- C3: tree builds are the largest single row for the two OptiX programs on Porto.
- C4: search launches alone stay within 20 percent of F562 and F561 for all three.

## Task 5: distance bits
- E1: one fixed other order of fused multiply adds reproduces the program's distance bits for every entry; ours are reproduced by fma(dz, dz, fma(dy, dy, dx*dx)) for every entry.
