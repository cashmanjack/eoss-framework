# Predictions: David's BVH layout spec on triangle GASes (2026-12-07, tethys; written before any dump of this task)
Scenes: triangle soups of known vertices, 1, 2, 4, 16, 1000, 100000 triangles, with and without compaction, built by OptiX in the dumping process (no TTU code for tasks 1, 2, 4).
Basis: notes/bvh_format.md (hypotheses from 2026-11) and F708 (custom primitive trees).
## Task 1 (fields)
- A1 Node size 128, origin floats, exponents in bytes 1..3, box = origin + [lo, hi+1] * 2^(e-135): holds on every node of every scene (95 percent).
- A2 Child record bytes: 6 bound bytes (x lo, x hi, y lo, y hi, z lo, z hi), byte 6 = meta (0xff on triangle slots), byte 7 = leaf flags. David's text ("bounds, meta, flags") is right; his diagram is the wrong one (85 percent).
- A3 +0x10 on triangle GASes: a relative BYTE offset to a leaf block, multiple of 128, node + value inside the leaf section for every node with leaf slots (75 percent). F708's triangle index reading fails on triangle GASes, because a block holds 3 to 4 triangles but the slot field advances blocks, not triangles (70 percent). A node with no leaf slots carries the offset of the first leaf block below it (50 percent), so many nodes share it.
- A4 +0x18 parent back pointer relative, correct (points back to the parent node) for every non root node (80 percent); root has a sentinel.
- A5 +0x1c child group pointer in 128 byte units from this node, 0x7fffffff = none: holds (97 percent).
- A6 +0x14 bits 28..31 = this node's slot in its parent (85 percent). Bits 24..27 = first triangle inside the first block, the block that +0x10 names (60 percent; most nodes 0). Bits 0..23: a count of triangles or blocks in the subtree, or a node index (30 percent for any one guess).
- A7 Compaction changes addresses and padding only, not one decoded field (tree by slot path, boxes, triangle lists equal) (85 percent).
## Task 2 (triangle block)
- B1 A block holds up to 4 triangles for 128 bytes, so 32 bytes per triangle: not three full float vertices (36 bytes). Vertices are stored as full floats with sharing inside the block (a vertex pool plus small indices), or quantized against the node grid. I give full floats with shared pool 55 percent, quantized 25 percent, other 20 percent.
- B2 The primitive id is a 32 bit word stored per triangle, plain (65 percent).
- B3 A bit exact decoder that reconstructs every triangle is possible for 1000 and 100k soups: 55 percent.
## Task 3 (hardware)
- C1 Overwriting one stored vertex float of one triangle (if full floats) changes the hit of exactly the rays the CPU says (hit before or after the move): 80 percent given B1 floats. The unit does not re-validate against the node box (the box is not rechecked at the triangle): 70 percent. If vertices are quantized the edit is a code step, not a float.
## Task 4
- D1 Type byte (bits 0..3 of the +0x00 word) takes 2 to 4 values (0x40 and 0x60 so far); 0x60 appears on nodes with internal children or with some property of the subtree (leaf only or not) (50 percent either way).
