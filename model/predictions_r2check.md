# Blind tool after revision 2.9: does its R2 measurement reproduce the two ratios? (2026-12-05, triton, RTX 6000 Ada, GPU 1, written before the code or any run)

The tool measures the ncu sum of GPU time of all optixLaunch kernels, original over register heap, exact builds, K 16, medians of 3. F565 measured wall clock launch times: 3.57 uniform (262,144 points = queries,
r0 0.0125), 1.28 Porto (1,000,000 points, 65,536 queries, r0 4.29e-6). Same inputs and r0 here.
- R-1: uniform 3.4 to 3.9.
- R-2: Porto 1.22 to 1.45 (ncu leaves out per launch overhead, so I expect it at or above 1.28).
