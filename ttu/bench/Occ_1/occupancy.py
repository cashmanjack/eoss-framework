"""Occ_1: slot occupancy of an OptiX GAS dump. usage: occupancy.py GAS LABEL   (prints one json line; walks from the root, must visit header +0x58 nodes)
Filled slot = not 'ff 00 00 00' in bytes 4..7. Internal child = byte 7 zero. Depth: deepest leaf slot, root = 1."""
import json, struct, sys, collections
d = open(sys.argv[1], 'rb').read(); u32 = lambda o: struct.unpack_from('<I', d, o)[0]; i32 = lambda o: struct.unpack_from('<i', d, o)[0]
root = struct.unpack_from('<Q', d, 0x20)[0]; nn = u32(0x58); nref = u32(0x60)
hist = collections.Counter(); hint = collections.Counter(); hleaf = collections.Counter(); depthmax = 0; seen = 0; leafslots = 0; internal = 0
byd = collections.defaultdict(lambda: [0, 0])    # depth -> [nodes, filled slots]
st = [(root, 1)]
while st:
    n, dep = st.pop(); seen += 1; ch = 0; lf = 0; rel = i32(n + 0x1c); k = 0
    for s in range(12):
        b = d[n + 0x24 + 8 * s: n + 0x28 + 8 * s]
        if b[0] == 0xff and b[1] == 0 and b[2] == 0 and b[3] == 0: continue
        if b[3] == 0: ch += 1; st.append((n + 128 * (rel + k), dep + 1)); k += 1
        else: lf += 1; depthmax = max(depthmax, dep)
    hist[ch + lf] += 1; hint[ch] += 1; hleaf[lf] += 1; leafslots += lf; internal += ch; byd[dep][0] += 1; byd[dep][1] += ch + lf
assert seen == nn, (seen, nn)
filled = [(s, c) for s, c in sorted(hist.items())]
mean = sum(s * c for s, c in filled) / nn
print(json.dumps(dict(label=sys.argv[2], bytes=len(d), nodes=nn, mean_filled=round(mean, 3), mean_internal=round(internal / nn, 3), mean_leaf_slots=round(leafslots / nn, 3), full12_pct=round(100 * hist[12] / nn, 1), le6_pct=round(100 * sum(c for s, c in hist.items() if s <= 6) / nn, 1),
    hist={s: c for s, c in filled}, depth=depthmax, leaf_slots=leafslots, refs_hdr60=nref, refs_per_leaf_slot=round(nref / max(1, leafslots), 3), by_depth={k: [v[0], round(v[1] / v[0], 2)] for k, v in sorted(byd.items())})))
