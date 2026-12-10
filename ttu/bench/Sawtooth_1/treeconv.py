"""Sawtooth_1: OptiX SM89 GAS dump -> flat tree for sawdmd.cpp. Node format F680 to F682 (BVH_5, BVH_7). usage: treeconv.py GAS TRIS OUT
Leaf references are primitive ids (decoded from the block footers); every block's first stored vertex is checked bit for bit against the input triangle named by its first id.
OUT: u32 magic, nn, nchild, nrefs, nblocks; node[nn] = (u32 first_child, u32 nchild); child[nchild] = (f32 lo[3], hi[3], i32 node or -1, u32 first_ref, u32 nref, u32 first_block, u32 nblock); u32 refs[nrefs].
Nodes are numbered breadth first (root 0); block numbers are 128 byte lines from the start of the leaf section."""
import os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'BVH_7'))
import blk  # noqa: E402


def main(gas, tris, out):
    d = open(gas, 'rb').read(); V = np.fromfile(tris, np.uint32).reshape(-1, 9)
    leaf = struct.unpack_from('<Q', d, 0x10)[0]; root = struct.unpack_from('<Q', d, 0x20)[0]; nn = struct.unpack_from('<I', d, 0x58)[0]
    cache = {}; checked = [0, 0]

    def block(o):
        c = cache.get(o)
        if c is None:
            b = d[o:o + 128]; nt = ((struct.unpack_from('<I', b, 124)[0] >> 20) & 15) + 1
            ids = [i & 0x0fffffff for i in blk.decode_ids(b, nt)[0]]
            checked[0] += 1
            if ids[0] >= len(V) or struct.unpack_from('<3I', b, 0) != tuple(int(x) for x in V[ids[0], :3]): checked[1] += 1
            c = cache[o] = ids
        return c
    queue = [root]; nodes = []; childs = []; refs = []; i = 0
    while i < len(queue):
        n = queue[i]; i += 1
        org = struct.unpack_from('<3f', d, n + 4); unit = [2.0 ** (d[n + 1 + a] - 135) for a in range(3)]
        rel = struct.unpack_from('<i', d, n + 0x1c)[0]; w10 = struct.unpack_from('<i', d, n + 0x10)[0]; w14 = struct.unpack_from('<I', d, n + 0x14)[0]
        cb = n + w10; ct = (w14 >> 24) & 15; k = 0; first = len(childs)
        for s in range(12):
            b = d[n + 0x20 + 8 * s: n + 0x28 + 8 * s]
            if b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0: continue
            lo = [org[a] + b[2 * a] * unit[a] for a in range(3)]; hi = [org[a] + (b[2 * a + 1] + 1) * unit[a] for a in range(3)]
            if b[7] == 0:
                childs.append((*lo, *hi, len(queue), 0, 0, 0, 0)); queue.append(n + 128 * (rel + k)); k += 1; continue
            eb = cb + 128 * (b[7] & 7); et = (b[7] >> 3) & 15
            if et == 15: eb += 128; et = 0
            o, t = cb, ct; fr = len(refs); blocks = []
            while (o, t) != (eb, et):
                assert o <= eb, 'slot walk ran past its end'
                ids = block(o)
                if t >= len(ids): o += 128; t = 0; continue
                if not blocks or blocks[-1] != o: blocks.append(o)
                refs.append(ids[t]); t += 1
            childs.append((*lo, *hi, -1, fr, len(refs) - fr, (blocks[0] - leaf) // 128, (blocks[-1] - blocks[0]) // 128 + 1))
            cb, ct = eb, et
        nodes.append((first, len(childs) - first))
    assert len(nodes) == nn, (len(nodes), nn)
    nblocks = (len(d) - leaf) // 128
    with open(out, 'xb') as f:
        f.write(struct.pack('<5I', 0x57415331, nn, len(childs), len(refs), nblocks))
        f.write(np.array(nodes, np.uint32).tobytes())
        rec = struct.Struct('<6fi4I'); f.write(b''.join(rec.pack(*c) for c in childs))
        f.write(np.array(refs, np.uint32).tobytes())
    print('nodes %d children %d refs %d blocks used %d of %d, first vertex mismatches %d' % (nn, len(childs), len(refs), checked[0], nblocks, checked[1]))
    assert checked[1] == 0


if __name__ == '__main__':
    main(*sys.argv[1:4])
