# Predictions: rehosted kernel fixes (2026-12-04, triton, GPU 1, written before any of these builds ran)
Base (F542): ours / harness OptiX 1.39 (C3), 1.73 (BIG). Fixes are cumulative. Ratios are of launch times from the same process, timing build, 8 warps per block.
Fix 1, the 14 words copied once into unused registers (R20 to R29, R36 to R39) and moved back each session: BIG 1.30 to 1.55; C3 1.1 to 1.3. (60 percent)
Fix 2, a point table in record order, one 16 byte cached load per candidate (no record load): a further 5 to 15 percent; BIG 1.2 to 1.45. (55 percent)
Fix 3, one shared constant record, 48 bytes in and 272 bytes out per query: BIG 1.15 to 1.4, C3 unchanged within 5 percent. (50 percent)
Target (BIG at or below 1.1 after fix 3): NOT reached (80 percent).
Every build: check_seq (rules unchanged), stage 0, then the smallest launch, results against OptiX and the CPU, and a comparison with the base build on a query set with neighbours and one without.
