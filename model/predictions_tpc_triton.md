# Predictions: light kernel TPC pairs and per node cost on triton, fresh Porto dry run (2026-12-05, triton, RTX 6000 Ada, GPU 1; written before any build or run of these tasks)

Runner ttu/bench/TPCFast_2 (tethys's TPCFast_1 kernels, 72 blocks for 142 SMs). Known from before: F583 on this chip, one SM 41.7 (old) and 93.9 (16 B record, no hoist, no fewer loads) rays/us on identical hit soup; F644 (RTX 4090) miss pairs old 1.30, 1.30, 1.13, 1.01 and fast 2.00, 1.42, 1.01, 1.00.

## Task 1: miss rays on 4, 16, 64, 256 triangles, one SM, sibling pair, two TPCs
- P1: old kernel sibling: 4 and 16 triangles 1.25 to 1.35, 64: 1.08 to 1.20, 256: 0.98 to 1.05. (80 percent)
- P2: fast kernel one SM on 4 and 16 triangles: 90 to 120 rays/us. (75 percent)
- P3: fast sibling on 4 triangles: 1.85 to 2.05. (70 percent)
- P4: fast sibling on 16 triangles: 1.25 to 1.60; 64 and 256: 0.97 to 1.08. (70 percent)
- P5: two TPCs 1.9 to 2.1 everywhere. (85 percent)
- P6: every ray equals OptiX, no fault. (90 percent)
- P7: nothing stored per ray, one SM, 4 and 16 triangles: within 10 percent of the fast kernel's one SM; 4 triangle sibling 1.8 to 2.05. (60 percent)

## Task 2: random miss rays, 100,000 triangle soup, one SM sustained
- N1: cycles per node entered 2.3 to 3.0 for the new record per ray kernel (F645: 2.7 on 81,920 distinct rays; nodes per ray 21.1). (70 percent)
- N2: the reused 640 ray set 2.5 to 3.5 cycles per node. (65 percent)
- N3: SM clock while busy (median) 2,450 to 2,700 MHz. (70 percent)

## Task 3: Porto 1M dry run after rule 2.14 (all ten steps; DRY RUN)
- D1: all ten steps complete. (80 percent)
- D2: TrueKNN predicted 69 to 74 ms (dry run 3: 74.5 with the broken calibration), measured 68 to 80 ms, ratio 0.9 to 1.15. (75 percent)
- D3: R2 measured 1.0 to 1.1 against 3.57 (outlier query). (90 percent)
- D4: v3 ratio 0.85 to 1.0; v2 1.6 to 1.9. (80 percent)
- D5: v1-S ratio 5 to 7; uncalibrated v1 11 to 14. (75 percent)
- D6: Arkade ratio 2.0 to 2.6; R1 0.95 to 1.05; R3 measured over predicted 1.9 to 2.4. (75 percent)
