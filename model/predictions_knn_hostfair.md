# Same host changes for the two OptiX kNN programs (2026-12-05, triton, written before any code, build or run)

All: RTX 6000 Ada, GPU 1, K 16, ray +x. Uniform: 262,144 points = queries. Porto: 1,000,000 points, first 65,536 as queries. Whole search with tree builds, warm, median of 10, ms.
Change to the program and the register heap program, host path only: after each launch a plain CUDA kernel turns the count (the stop rule is already applied by the raygen program on the GPU) into one status word
per active query and keeps finished lists on the GPU; only the status words are downloaded per round; the final lists are downloaded once. Device programs unchanged. F568's builds are kept as the base.

- H1: 0 wrong against CPU exact for all three on both inputs.
- H2: total, uniform: program 19.5 to 22.5; register heap 9.8 to 11.8; ours 10.2 to 10.9.
- H3: total, Porto: program 36.5 to 39.5; register heap 33.5 to 36.5; ours (host unchanged) 32 to 34.
- H4: search launches of each program within 8 percent of F568.
- H5: uniform: register heap and ours within 10 percent of each other (no clear winner). Porto: ours lowest, by 1 to 10 percent over the register heap program.
