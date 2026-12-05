# Precision of the unit's box and triangle tests: predictions (2026-12-04, tethys, RTX 4090 GPU 1; written before any run)

## Box tests
Own one node trees (one custom leaf box with exact faces: world = origin + k 2^(e-135)) written into our GAS; OptiX's intersection program calls are the hardware's accept decision (our TTU
code repeats a subset, same rays). Cell sizes u = 2^-12, 2^-8, 2^-4, 1, 2^4; box widths 1, 16, 255 cells; node origin 0, 1, 100, 10,000.
- point queries (zero length rays) at offsets outward from a face, from 0 float steps upward;
- rays from distance D (1 to 2^24 cells) passing a given offset outside a face, axis aligned and oblique, compared with an exact slab test in float64.
Predictions:
- Q1: no false negative: every ray or point that exactly hits (or lies on) the box is accepted, in every configuration. (85 percent)
- Q2: point queries are accepted up to some offset beyond the face, and that offset is a small multiple (at most 8) of the float32 spacing at the face coordinate or at the box's offset from the node origin, not a fraction of a cell. (50 percent)
- Q3: for rays, the largest accepted offset grows with the distance D, roughly in proportion to D times 2^-24 (within a factor 16). (60 percent)
- Q4: F528's 0.013 (cell 1/16, so about 0.2 cells) does not reappear for exact point queries. (50 percent)
## Triangle tests
Jittered height field meshes (shared edges and vertices), rays aimed at points on interior edges and at interior vertices, from several distances, mesh placed at several offsets and
scales; exact lattice cases with axis aligned rays through vertices and edges. A leak = no hit.
- T1: zero leaks in every case (OptiX documents watertight triangle intersection). (90 percent)
- T2: for exact lattice rays through a shared edge or vertex the reported primitive is one of the triangles that touch it. (95 percent)
Not covered: whether one ray gets two hits on a shared edge; instances and motion; compressed or opacity micromaps.
