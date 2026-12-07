"""Test the leaf window reading. usage: leafmap.py GAS TRIS
Reading D (David): +0x10 = byte offset from the node to its first leaf block; +0x14 bits 24..27 = first triangle in that block; slot byte 7: bit 7 leaf, bits 3..6 = end triangle, bits 0..2 = blocks advanced;
the next slot starts where this one ends. CORRECTION found with chain.py: end triangle 15 means the block is used up (next slot starts at triangle 0 of the next block).
Test: decoded triangles of every slot against the slot's quantized box (inside; or hull overlap and box inside hull + 1 unit = a split reference clipped to the slot). Counts only."""
import sys, struct, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import blocks2
C = collections.Counter
d = open(sys.argv[1], 'rb').read(); raw = open(sys.argv[2], 'rb').read(); T = struct.unpack('<%df' % (len(raw) // 4), raw)
NT = len(T) // 9
leaf = struct.unpack_from('<Q', d, 0x10)[0]; root = struct.unpack_from('<Q', d, 0x20)[0]; nn = struct.unpack_from('<I', d, 0x58)[0]
f32 = lambda u: struct.unpack('<f', struct.pack('<I', u))[0]
U = lambda x: struct.unpack('<I', struct.pack('<f', x))[0]
def block_tris(o):
    try: nt, ids, uniq, tris, pos = blocks2.decode_block(d[o:o + 128])
    except Exception: return 0, [], False
    good = pos <= 896 and all(u < NT and tris[u] == tuple(tuple(U(T[9 * u + 3 * a + c]) for c in range(3)) for a in range(3)) for u in uniq)
    return nt, [tuple(tuple(f32(x) for x in v) for v in tris[i]) for i in ids], good
stat = C(); cache = {}
def bt(o):
    if o not in cache: cache[o] = block_tris(o)
    return cache[o]
for n in range(root, root + 128 * nn, 128):
    org = struct.unpack_from('<3f', d, n + 4); unit = [2.0 ** (d[n + 1 + a] - 135) for a in range(3)]
    w10 = struct.unpack_from('<i', d, n + 0x10)[0]; w14 = struct.unpack_from('<I', d, n + 0x14)[0]
    slots = []
    for s in range(12):
        b = d[n + 0x20 + 8 * s: n + 0x28 + 8 * s]
        if b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0: continue
        if b[7]: slots.append(b)
    if not slots: continue
    cb = n + w10; ct = (w14 >> 24) & 15
    if cb < leaf or cb + 128 > len(d) or (cb & 127): stat['start block outside leaf section or unaligned'] += 1; continue
    for b in slots:
        adv = b[7] & 7; et = (b[7] >> 3) & 15; eb = cb + 128 * adv
        if et == 15: eb += 128; et = 0
        tris = []; o = cb; t = ct; okb = True
        while (o, t) != (eb, et) and o <= eb:
            nt, tl, good = bt(o)
            if not good: okb = False; break
            if t >= nt: o += 128; t = 0; continue
            tris.append(tl[t]); t += 1
        if not okb or (o, t) != (eb, et): stat['slot walk unusable'] += 1; cb, ct = eb, et; continue
        box = [(org[a] + b[2 * a] * unit[a], org[a] + (b[2 * a + 1] + 1) * unit[a]) for a in range(3)]
        ins = all(all(box[a][0] <= v[a] <= box[a][1] for a in range(3)) for tr in tris for v in tr)
        hull = [(min(v[a] for tr in tris for v in tr), max(v[a] for tr in tris for v in tr)) for a in range(3)]
        ov = all(hull[a][0] <= box[a][1] and box[a][0] <= hull[a][1] for a in range(3))
        sub = all(box[a][0] >= hull[a][0] - unit[a] and box[a][1] <= hull[a][1] + unit[a] for a in range(3))
        stat['inside' if ins else ('split-like: hull overlaps and box inside hull+1 unit' if sub else ('overlap only' if ov else 'DISJOINT'))] += 1
        stat['slot has %d triangles' % len(tris)] += 1
        cb, ct = eb, et
print(sys.argv[1].split('/')[-1], dict(sorted(stat.items())))
