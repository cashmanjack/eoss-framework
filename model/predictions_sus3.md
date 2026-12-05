# Predictions: F540's sustained sibling cases with the 16 byte record kernel (2026-12-05, triton, RTX 6000 Ada, GPU 1; written before any build or run)

F643 (tethys): with 56 bytes stored per ray one SM is limited by the kernel's own stores on short queries; with one 16 byte record it is 2.5 times faster.
Same scenes, warps (20), rays per lane (64) and placements as F540. New kernel: F643's coalesced record plus the SM filter (96 registers). The old kernel is rerun beside it.
Old values (F540), sibling pair / one SM: identical miss (par:256) 1.02; identical hit (soup s 0) 1.30; s 0.02, 0.1, 0.4, 1: 1.31, 1.11, 1.07, 1.06. Two TPCs 2.00.

- K1: identical hit, one SM: the new kernel is at least 1.8 times the old kernel's rays per microsecond.
- K2: identical miss (long queries), one SM: new over old 0.95 to 1.10, pair ratio 0.98 to 1.08.
- K3: identical hit and s 0.02: pair ratio 0.98 to 1.15 (the old 1.30 came with the stores; a TPC resource shared by both SMs then binds).
- K4: s 0.1, 0.4, 1: pair ratio 0.98 to 1.12.
- K5: two TPCs 1.85 to 2.05 in every case.
- K6: the old kernel rerun reproduces F540's pair ratios within 0.05.
