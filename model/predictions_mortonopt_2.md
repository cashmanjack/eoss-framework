# MortonOpt_1 task 2 predictions: coarse radix sort (written 2026-12-09 after task 1, before any task 2 run)

Same workload. 30 bit origin Morton key, CUB radix sort on bits [30-W, 30) for W = 12, 16, 20, 24, 30, and [0, 32); also 15 (task 1). Indirect indexing, both output variants.

- Q1 (85): key + sort time grows in steps with the number of 8 bit radix passes: W 12 and 16 (2 passes) about equal, 20 and 24 (3 passes) about equal and slower, 30 and 32 (4 passes) slowest.
- Q2 (60): trace time stops improving by W = 15 to 18; below 15 (W = 12) it is more than 5 percent worse.
- Q3 (60): the best end to end width is 16.
- Q4 (80): W = 30 is at least 0.2 ms slower end to end than the best width.
