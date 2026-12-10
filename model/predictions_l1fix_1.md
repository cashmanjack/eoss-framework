# Predictions: rerun F691 to F694 with the L1 allocating setup loads (tethys, RTX 4090 GPU 1, written 2026-12-09 before any run)

Workloads: 8,000,000 triangle soup with 7,574,432 random rays; Rungholt with 5,730,048 bounce rays. "Fixed" = triton's F732 change (15 setup words L1 allocating). 16 warps per block unless said.

- P1 (95): every arm matches OptiX on every ray.
- P2 (75): soup natural order does not move by more than 5 percent (10.3 ms; the RT unit is the limit).
- P3 (65): Morton baseline trace (gathered rays, 2.01 to 2.14 ms before) falls 3 to 20 percent; end to end 4.4 to 4.9 ms.
- P4 (60): indexed trace falls 5 to 25 percent: sorted output 2.41 to 1.9 to 2.3 ms, hits[idx] 2.90 to 2.3 to 2.8 ms.
- P5 (65): Rungholt natural falls from 1.33 to 0.60 to 0.85 ms and is at or below OptiX (0.87).
- P6 (55): on Rungholt 4 warps per block is within 8 percent of 16; on the soup within 5 percent.
- P7 (60): Morton through OptiX (sort, gather, optixLaunch, scatter of 32 byte records) is slower end to end than our fixed baseline pipeline.
- P8 (65): Rungholt sorting still loses against the fixed natural order.
