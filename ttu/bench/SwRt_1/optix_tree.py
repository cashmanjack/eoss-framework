"""Node count and depth of OptiX's triangle GAS from a setup3 --dump-gas file (words only, no bytes printed): internal nodes, leaf slots, depth, children per node, GAS bytes per triangle.
Layout as notes/bvh_format.md: root at the offset in header +0x20; node = 128 bytes: +0x1c first internal child (relative, 128 byte units), 12 slots of 8 bytes at +0x20 (byte 7 type: 0 internal, nonzero leaf,
empty slot = second word 0xff). Level by level with numpy.   usage: optix_tree.py GAS.bin NTRIS"""
import json, struct, sys
import numpy as np
f, ntri = sys.argv[1], int(sys.argv[2])
g = np.fromfile(f, dtype=np.uint8); size = len(g)
hdr = g[:0x100].view('<u4'); root = int(hdr[0x20 // 4]) // 128; n_internal_hdr = int(hdr[0x58 // 4]); ntri_hdr = int(hdr[0x60 // 4])
nodes = g[:size // 128 * 128].reshape(-1, 128)
frontier = np.array([root]); depth = 0; internal = 0; leaf_slots = 0; leaf_depth_sum = 0; maxd = 0; kids_sum = 0; blocks = 0
while len(frontier):
    nd = nodes[frontier]; internal += len(frontier)
    rel = nd[:, 0x1c:0x20].copy().view('<i4')[:, 0].astype(np.int64)
    slots = nd[:, 0x20:0x80].reshape(-1, 12, 8); w1 = slots[:, :, 4:8].copy().view('<u4')[:, :, 0]; typ = slots[:, :, 7]
    empty = (w1 == 0xff); isint = (~empty) & (typ == 0); isleaf = (~empty) & (typ != 0)
    leaf_slots += int(isleaf.sum()); leaf_depth_sum += int(isleaf.sum()) * (depth + 1); blocks += int((typ[isleaf] & 7).sum())
    if isleaf.any(): maxd = max(maxd, depth + 1)
    kids_sum += int((isint | isleaf).sum())
    k = np.cumsum(isint, axis=1) - 1
    child = (frontier[:, None] + rel[:, None] + k)[isint]
    frontier = child; depth += 1
out = dict(gas_bytes=int(size), bytes_per_triangle=size / ntri, internal_nodes=internal, header_internal=n_internal_hdr, header_triangle_refs=ntri_hdr, leaf_slots=leaf_slots, depth_max=maxd, mean_leaf_slot_depth=leaf_depth_sum / leaf_slots,
           children_per_node=kids_sum / internal, internal_per_triangle=internal / ntri, leaf_blocks_advanced=blocks)
print(json.dumps(out))
