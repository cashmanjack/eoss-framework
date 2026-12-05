# Precision of the box and triangle tests: results (2026-12-04, tethys, RTX 4090 GPU 1)
Predictions model/precision/predictions.md. Driver ttu/bench/Prec_1/run.py. Raw in /dev/shm/prec only. No fault, no hang.

## Box tests (custom primitive leaf boxes built by OptiX; tested box = the quantized box read from the node; 48 scenes: half widths 2^-10 to 64, cells 7.6e-6 to 2,048, centre coordinate 0, 100, 10,000)
No false negative: every ray or point that exactly hits the quantized box was accepted, in every scene and ray kind.
How far outside the box is still accepted, in cells of the node's 8 bit grid (largest accepted):
| ray | slack in cells |
|---|---|
| point (zero length) | largest accepted 1/256 (38 of 48 scenes; the other 10 accepted nothing outside). Not a sharp edge: in 29 scenes some points were rejected at an offset where others were accepted, and 7 rejected a point at about 1/340 |
| axis aligned passing the face, origin 1 or 256 cells away | about 1/256 |
| same, origin 65,536 cells away | 1/64 |
| same, origin 2^24 cells away | 4 to 8 |
| head on, ending short of the face, from 1 or 256 cells / 65,536 cells | 1/512 / 1/2 |
| oblique, origin 4 or 256 cells away | median under 0.01, up to 0.8 |
| oblique, 65,536 cells | median 0.11 to 0.13, up to 0.9 |
| oblique, 2^20 cells | median about 1.2, up to 3.3 |
- So the slack scales with the node's cell, not with float32 spacing, and grows with ray distance, roughly distance x 2^-22 for axis aligned rays.
- The builder adds its own rounding on top: quantized faces lie up to 0.94 cells outside the exact primitive box. With a far second primitive (anchor 4,096 half widths away) a cell is many times the box, and the box tested was about 30 half widths too large per side.
- Our traversal group on 12 of the scenes: 24,576 rays, accept decision identical to OptiX's on all.
- F528's point accepted 0.013 units outside a box (cell 1/16, about 0.2 cells) did NOT reproduce here and is not explained.

## Triangle tests (OptiX closest hit only)
- Jittered height field, rays aimed at interior edge points and vertices, 3 scales, offsets 0, 1,000, 1e6, distance 2 to 10,000 scales: 36 cases of 65,536 rays, 0 leaks.
- Exact lattice, rays exactly through vertices, edge and diagonal midpoints: 20 cases of 3,584 rays, 0 leaks, the reported triangle always touches the point.
- Control: 1 in 100 triangles removed, exactly the 82 rays aimed at them miss.
- Harness bug found and fixed: the first run used the box scene's device program, which returns no primitive index; its "triangle does not touch" counts were meaningless (its leak counts were the same, 0).

## Predictions
Q1 held. Q2 MISSED (the slack is a fraction of a cell, not a few float steps). Q3 held (about distance x 2^-22, 4 times the central guess). Q4 held. T1, T2 held.

## Limits
Custom leaf boxes only, one node, one or two primitives; internal node boxes, instances, motion and triangle leaf boxes not tested. Two hits on a shared edge not counted. Coordinates up to 1e6. One GPU.
