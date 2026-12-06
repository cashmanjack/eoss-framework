"""Dag_1 (PREPARED, NOT RUN, no GPU): tree edits for a node shared by two parents (DAG) and a child pointing back to an ancestor (cycle), on a dumped OptiX GAS
(format: ttu/bench/BVH_5/gas.py; the dump file is private, only structure words leave this tool). An edit is a list of pokes (byte offset in the GAS, new u32) at node words
+0x1c (offset in 128 byte nodes to the first internal child; internal children are contiguous) and +0x10 (byte offset to the node's leaf base). Nothing is written to a GPU here:
the pokes are applied to a COPY of the dump and a CPU walk (visit cap, cycle detection) predicts what a ray would be offered.

    edit.py DUMP.bin share|share_leaf|cycle_parent|cycle_root|cycle_self   print the chosen nodes, the pokes and a CPU prediction for sample rays (private output: stays in notes/)
    edit.py DUMP.bin KIND emit POKES.txt        also write the pokes, one `byte_offset int32_value` per line (the file a future setup3 --poke would read; new file only)
"""
import os, struct, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'BVH_5'))
import gas


def tree(d):
    """{off: dict(depth, parent, nint (internal children), slots)}"""
    W = gas.walk(d)
    for off, n in W.items():
        n['slots'] = list(gas.slots(d, off)); n['nint'] = sum(1 for s in n['slots'] if s[1] == 'node')
    return W


def first_child(d, off): return off + 0x80 * struct.unpack_from('<i', d, off + 0x1c)[0]


def ancestors(W, off):
    a = []
    while W[off]['parent'] is not None: off = W[off]['parent']; a.append(off)
    return a


def edit(d, kind):
    """Returns (pokes, text). pokes = [(offset, u32 or int32)]."""
    W = tree(d)
    if kind in ('share', 'share_leaf'):
        # P1, P2: two non root nodes at the same depth, neither an ancestor of the other, with the same number (>= 1) of internal children (share) or leaf slots only (share_leaf)
        by = {}
        for off, n in W.items():
            if n['depth'] >= 1 and (n['nint'] >= 1 if kind == 'share' else n['nint'] == 0): by.setdefault((n['depth'], n['nint']), []).append(off)
        cand = [(k, v) for k, v in sorted(by.items(), key=lambda kv: (-kv[0][0], kv[0][1])) if len(v) >= 2]
        (dep, k), v = cand[0]
        # prefer neighbours in x: the two with the closest box origins along x so one long ray along +x crosses both regions
        boxes = {o: W[o]['slots'] and min(s[3][0][0] for s in W[o]['slots']) for o in v}
        v = sorted(v, key=lambda o: boxes[o]); p1, p2 = v[0], v[1]
        if kind == 'share':
            new = (first_child(d, p1) - p2) // 0x80
            return [(p2 + 0x1c, new)], 'share: node %#x (depth %d, %d internal children) now uses node %#x\'s internal children; old rel %d new rel %d' % (p2, dep, k, p1, struct.unpack_from('<i', d, p2 + 0x1c)[0], new)
        new = struct.unpack_from('<i', d, p1 + 0x10)[0]
        return [(p2 + 0x10, new)], 'share_leaf: node %#x (depth %d, leaf slots only) now uses node %#x\'s leaf base (rel %d, old %d)' % (p2, dep, p1, new, struct.unpack_from('<i', d, p2 + 0x10)[0])
    # cycles: N has exactly one internal child C; N's first internal child becomes an ancestor A (or N itself)
    cand = sorted([o for o, n in W.items() if n['nint'] == 1 and n['depth'] >= 2], key=lambda o: -W[o]['depth'])
    n = cand[0]; anc = ancestors(W, n)
    a = {'cycle_parent': anc[0], 'cycle_root': anc[-1], 'cycle_self': n}[kind]
    new = (a - n) // 0x80
    return [(n + 0x1c, new)], 'cycle: node %#x (depth %d, one internal child %#x) now has %s %#x (depth %d) as its internal child; old rel %d new rel %d' % (n, W[n]['depth'], first_child(d, n), kind[6:], a, W[a]['depth'], struct.unpack_from('<i', d, n + 0x1c)[0], new)


def apply(d, pokes):
    e = bytearray(d)
    for off, v in pokes: struct.pack_into('<i', e, off, v)
    return bytes(e)


def walk_ray(d, o, dr, cap=2000):
    """CPU walk with box tests (float64, as Cost_3.counts) over the (possibly edited) structure. Returns (leaf slots offered, in visit order, as (node, slot)), nodes entered, 'cycle' if cap reached."""
    root = struct.unpack_from('<Q', d, 0x20)[0]; leaves, n, st = [], 0, [root]; o = np.asarray(o, float); dr = np.asarray(dr, float)
    while st:
        if n >= cap: return leaves, n, True
        off = st.pop(); n += 1
        for s, kind, c, box in gas.slots(d, off):
            B = np.array(box); t0 = (B[:, 0] - o) / dr; t1 = (B[:, 1] - o) / dr
            if max(np.minimum(t0, t1).max(), 0) <= np.maximum(t0, t1).min():
                if kind == 'leaf': leaves.append((off, s))
                else: st.append(c)
    return leaves, n, False


if __name__ == '__main__':
    d = open(sys.argv[1], 'rb').read(); kind = sys.argv[2]
    pokes, text = edit(d, kind); e = apply(d, pokes); print(text, '\npokes (offset, value):', pokes)
    if len(sys.argv) > 4 and sys.argv[3] == 'emit':
        with open(sys.argv[4], 'x') as f: f.write(''.join('%d %d\n' % pv for pv in pokes))
    root = struct.unpack_from('<Q', d, 0x20)[0]
    boxes = [s[3] for s in gas.slots(d, root)]; lo = np.min([[b[a][0] for a in range(3)] for b in boxes], 0); hi = np.max([[b[a][1] for a in range(3)] for b in boxes], 0)
    print('scene box', lo, hi)
    ctr = (lo + hi) / 2
    for name, o, dr in (('+z at the middle', [ctr[0], ctr[1], lo[2] - 1], [1e-9, 1e-9, 1]), ('+x at the middle', [lo[0] - 1, ctr[1], ctr[2]], [1, 1e-9, 1e-9]), ('+y at the middle', [ctr[0], lo[1] - 1, ctr[2]], [1e-9, 1, 1e-9])):
        a, na, ca = walk_ray(d, o, dr); b, nb, cb = walk_ray(e, o, dr)
        print('ray %-17s: before %d leaf slots %d nodes; after %d leaf slots %d nodes%s; duplicate slots after %d' % (name, len(a), na, len(b), nb, ' CYCLE (cap)' if cb else '', len(b) - len(set(b))))
