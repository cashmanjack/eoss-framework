# Predictions: four candidates per iteration, step 2 (2026-12-04, triton, GPU 1, written before the build exists)
Base for the comparison: step 1 (fix 3 with --sched). Change: four 16 byte point loads per iteration from consecutive records, the four tests interleaved, up to four neighbour stores through four address registers; table padded by 3 entries; out record 72 words. New check_seq rule for the four stores.
Predicted launch time change against step 1:
- Porto trajectory: 10 to 22 percent faster. Porto Morton: 8 to 20 percent faster. (55 percent each)
- Uniform 262,144: within 3 percent. (60 percent)
