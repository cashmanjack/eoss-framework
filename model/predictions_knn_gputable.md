# Our kNN host path: point table on the GPU, download only what is used (2026-12-05, triton, written before any code, build or run)

Same inputs and measure as F565: uniform 262,144 points (queries = points) and Porto 1M with its first 65,536 points as queries, K 16, ray +x, GPU 1, median of 10 warm searches, ms. The traversal group and
the search kernel are unchanged. Change to our host path only: a plain CUDA kernel builds the point table from the tree's records; after each launch a plain CUDA kernel applies the stop rule, keeps the finished
lists on the GPU and leaves one status word per active query to download; the final lists (32 words per query) are downloaded once. The two OptiX programs' host code is not changed.

## Task 2
- G1: 0 wrong against CPU exact on both inputs.
- G2: the GPU table equals the CPU built table byte for byte in every round checked.

## Task 3 (ours)
- T1: point table, summed over rounds: uniform 0.1 to 1.0 (was 3.29), Porto 0.3 to 3 (was 58.83).
- T2: downloads: uniform 0.5 to 2.5 (was 7.63), Porto 0.3 to 1.5 (was 2.09).
- T3: other host work (setup, upload, stop rule): uniform 3 to 8 (was 11.63), Porto 1.5 to 4 (was 4.63).
- T4: search launches within 10 percent of 1.37 and 4.27.
- T5: total with tree builds: uniform 8 to 15, below the register heap program (14.9); Porto 25 to 33, below both OptiX programs (38 to 40).
- T6: the two OptiX programs' totals within 5 percent of F565.
- Known weakness of any win: the OptiX programs download the whole heap and run the stop rule on the host in every round; they could get the same change and do not here.
