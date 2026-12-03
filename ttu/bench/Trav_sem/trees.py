"""Hand built trees for the custom primitive GAS (Trav_sem). Node encoder, well formedness check, ray set, order models. No GPU.

Coordinates: grid faces 0..256, world = -8 + k / 16 (node origin (-8, -8, -8), exponent byte 131 on every axis).
Tree: a node is a list of children in SLOT order. Child = Leaf(box, labels) or Node(children); box = ((x0, x1), (y0, y1), (z0, z1)) in grid faces.
Every tree here is well formed: children inside parents, each node and record used once, no cycles.

    trees.py selftest GAS...      re-encode every node of saved OptiX custom GAS dumps; must be byte identical
    trees.py predict OUT.json     rays and the predicted candidate sequence per tree and ray
"""
import json, math, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5'))
import gas  # noqa: E402

ORG, EXP = (-8.0, -8.0, -8.0), 131
EMPTY = bytes([0, 0, 0, 0, 0xff, 0, 0, 0])
MAGIC = 0x31565254


class Leaf:
    def __init__(self, box, *labels):
        self.box, self.labels = box, list(labels)


class Node:
    """None in the child list = an empty slot (slot gap, F523 trees). box = the box the PARENT declares for this node; given explicitly only for the
    child-outside-parent trees, otherwise the union of the children."""
    def __init__(self, *kids, box=None):
        used = [k for k in kids if k is not None]
        assert used and len(kids) <= 12
        self.kids = list(kids)
        self.box = box if box is not None else tuple((min(k.box[a][0] for k in used), max(k.box[a][1] for k in used)) for a in range(3))


def X(x0, w=5, y=(96, 160), z=(96, 160)):
    return ((x0, x0 + w), y, z)


def encode_node(flags, exps, org, ptr_rec, slot_in_parent, parent_rel, child_rel, slots):
    """slots: list of 8 byte strings (at most 12). ptr_rec: bits 0..43 of the u64 at +0x10 (host adds the record table address / 8)."""
    q = (ptr_rec & ((1 << 44) - 1)) | (slot_in_parent << 60)
    b = struct.pack('<B3B3fQii', flags, *exps, *org, q, parent_rel, child_rel)
    b += b''.join(slots) + EMPTY * (12 - len(slots))
    assert len(b) == 128
    return b


def compile_tree(root, slot_override=None):
    """-> (node bytes list, records [(label, 0)]). Internal children of a node are contiguous, in slot order; records consecutive in slot order."""
    order, info = [root], [dict(parent=None, slot=15)]
    first = []
    i = 0
    while i < len(order):
        kids = [(s, k) for s, k in enumerate(order[i].kids) if isinstance(k, Node)]
        first.append(len(order) if kids else None)
        for s, k in kids:
            order.append(k); info.append(dict(parent=i, slot=s))
        i += 1
    nodes, recs = [], []
    for i, n in enumerate(order):
        base, slots = len(recs), []
        for k in n.kids:
            if k is None:
                slots.append(EMPTY)
                continue
            q = [v for a in range(3) for v in (k.box[a][0], k.box[a][1] - 1)]
            assert all(0 <= v <= 255 for v in q) and all(k.box[a][1] > k.box[a][0] for a in range(3))
            if isinstance(k, Node):
                slots.append(bytes(q + [0xff, 0]))
            else:
                assert 1 <= len(k.labels) <= 15
                slots.append(bytes(q + [0, 0x40 | len(k.labels)]))
                recs += k.labels
        par = info[i]['parent']
        nodes.append(encode_node(0, (EXP,) * 3, ORG, base if base < sum_records(root) else 0, (slot_override or {}).get(i, info[i]['slot']), 0 if par is None else par - i,
                                 0x7fffffff if first[i] is None else first[i] - i, slots))
    assert sorted(recs) == list(range(len(recs))), 'labels must be 0..n-1, each once'
    return nodes, recs


def sum_records(n):
    return sum(sum_records(k) if isinstance(k, Node) else len(k.labels) for k in n.kids if k is not None)


def patch_file(root, root_off, rec_off, slot_override=None):
    nodes, recs = compile_tree(root, slot_override)
    return struct.pack('<5I', MAGIC, root_off, rec_off, len(nodes), len(recs)) + b''.join(nodes) + b''.join(struct.pack('<II', r, 0) for r in recs)


def check_wellformed(d, root, contain=True, slot_override=None):
    """On a GAS read back from the device: walk it, check containment, single use, and that it equals the intended tree."""
    W = gas.walk(d)
    nodes, recs = compile_tree(root, slot_override)
    assert len(W) == len(nodes)
    me, rt = struct.unpack_from('<Q', d, 0xd0)[0], struct.unpack_from('<I', d, 0xa0)[0]
    roff = struct.unpack_from('<Q', d, 0x20)[0]
    for k, nb in enumerate(nodes):
        got = bytearray(d[roff + 128 * k: roff + 128 * k + 128])
        q = struct.unpack_from('<Q', got, 0x10)[0]
        idx = ((q & ((1 << 44) - 1)) - ((me + rt) >> 3))
        struct.pack_into('<Q', got, 0x10, (q >> 44 << 44) | idx)
        assert bytes(got) == nb, 'node %d differs from the intended bytes' % k
    for off, n in W.items():
        if contain and n['box'] is not None:
            for s in gas.slots(d, off):
                assert all(n['box'][a][0] <= s[3][a][0] and s[3][a][1] <= n['box'][a][1] for a in range(3)), 'child outside parent'
    assert [struct.unpack_from('<I', d, rt + 8 * i)[0] for i in range(len(recs))] == recs
    return True


# ---- rays -------------------------------------------------------------------
def W_(k):
    return -8.0 + k / 16.0


def rays():
    R = []
    add = lambda o, d, tmin=0.0, tmax=1e16: R.append((tuple(o), tmin, tuple(np.array(d, float) / np.linalg.norm(d)), tmax))
    add((-10, 0, 0), (1, 0, 0)); add((10, 0, 0), (-1, 0, 0))
    for k, s in ((45, 1), (95, 1), (135, 1), (175, 1), (95, -1), (175, -1)):
        add((W_(k), 0, 0), (s, 0, 0))
    for o in range(8):
        d = np.array([1 if o & 1 else -1, 0.04 if o & 2 else -0.04, 0.06 if o & 4 else -0.06])
        add(-10 * d, d)
    for _ in range(4):
        add((-10, 0, 0), (1, 0, 0))
    add((-10, 0, 0), (1, 0, 0), tmin=W_(57) + 10); add((-10, 0, 0), (1, 0, 0), tmin=W_(107) + 10)
    add((-10, 0, 0), (1, 0, 0), tmax=W_(75) + 10); add((-10, 0, 0), (1, 0, 0), tmax=W_(35) + 10)
    add((-10, .5, .25), (1, 0, 0)); add((-10, -1.5, 0), (1, 0, 0)); add((-10, 1.9, 1.9), (1, 0, 0)); add((-10, 3, 0), (1, 0, 0))
    add((10, .5, .25), (-1, 0, 0)); add((0.03, 0.01, 0.02), (0, 1, 0)); add((0.03, -10, 0.02), (0, 1, 0)); add((-10, 7, 7), (1, 0, 0))
    assert len(R) == 32
    return R


def ray_bytes():
    return b''.join(struct.pack('<8f', *o, tmin, *d, tmax) for o, tmin, d, tmax in rays())


# ---- order models -----------------------------------------------------------
def slab(box, ray):
    o, tmin, d, tmax = ray
    o = [float(np.float32(v)) for v in o]; d = [float(np.float32(v)) for v in d]
    tn, tf, tx = -math.inf, math.inf, None
    for a in range(3):
        lo, hi = W_(box[a][0]), W_(box[a][1])
        if d[a] == 0:
            if not lo <= o[a] <= hi:
                return None
            continue
        t0, t1 = sorted(((lo - o[a]) / d[a], (hi - o[a]) / d[a]))
        tn, tf = max(tn, t0), min(tf, t1)
    raw_n, raw_f = tn, tf
    tn, tf = max(tn, float(np.float32(tmin))), min(tf, float(np.float32(tmax)))
    return (tn, raw_n, raw_f) if tn <= tf else None


KEYS = {   # sort key of a hit child: (slab result, slot)
    'entry_then_slot': lambda h, s: (h[0], s),      # entry distance clamped to tmin
    'rawentry_then_slot': lambda h, s: (h[1], s),   # entry distance not clamped
    'entry_then_revslot': lambda h, s: (h[0], -s),
    'slot': lambda h, s: (s,),
    'exit': lambda h, s: (h[2], s),
    'centre': lambda h, s: (h[1] + h[2], s),
}


def predict(root, ray, key='entry_then_slot', depth_first=True):
    """Candidate labels in order (a multi record leaf gives its labels in record order)."""
    k = KEYS[key]
    out = []

    def hits(n, path):
        for s, c in enumerate(n.kids):
            if c is None:
                continue
            h = slab(c.box, ray)
            if h is not None:
                yield k(h, s), path + (s,), c
    if depth_first:
        def rec(n):
            for _, _, c in sorted(hits(n, ()), key=lambda x: x[0]):
                if isinstance(c, Node):
                    rec(c)
                else:
                    out.extend(c.labels)
        rec(root)
    else:   # global best first over all opened children
        q = list(hits(root, ()))
        while q:
            q.sort(key=lambda x: (x[0][0], x[1]))
            _, path, c = q.pop(0)
            if isinstance(c, Node):
                q += list(hits(c, path))
            else:
                out.extend(c.labels)
    return out


# ---- trees ------------------------------------------------------------------
def leaves_at(xs, labels=None, w=5):
    labels = labels if labels is not None else range(len(xs))
    return [Leaf(X(x, w), l) for x, l in zip(xs, labels)]


def interleave(depth, fan, xs):
    """Complete tree of the given depth and fan; leaf positions assigned so that every level's siblings interleave along x."""
    n = fan ** depth
    lab = [0]

    def rec(level, index):
        if level == depth:
            l = lab[0]; lab[0] += 1
            return Leaf(X(xs[index], 3), l)
        return Node(*[rec(level + 1, index + c * fan ** level) for c in range(fan)])
    assert len(xs) == n
    return rec(0, 0)


def all_trees():
    pos = [20 + 20 * i for i in range(12)]
    T = {}
    perm8 = [5, 2, 7, 0, 3, 6, 1, 4]
    T['sibs8'] = Node(*[Leaf(X(pos[p], 10), s) for s, p in enumerate(perm8)])
    T['sibs8r'] = Node(*[Leaf(X(pos[p], 10), s) for s, p in enumerate(perm8[::-1])])
    T['sibs12'] = Node(*[Leaf(X(pos[p], 10), s) for s, p in enumerate([9, 3, 11, 0, 6, 1, 10, 4, 8, 2, 7, 5])])
    T['span'] = Node(Leaf(X(80, 2), 0), Leaf(X(40, 160), 1), Leaf(X(60, 40), 2), Leaf(X(10, 140), 3))
    T['ties'] = Node(*[Leaf(X(100, w), s) for s, w in enumerate((40, 10, 60, 20, 50, 30))])
    T['nested'] = Node(*[Leaf(((128 - r, 128 + r), (128 - r, 128 + r), (128 - r, 128 + r)), s) for s, r in enumerate((20, 50, 35, 65))])
    rng = np.random.default_rng(7)
    obl = []
    for s in range(12):
        c = rng.integers(60, 196)
        w = rng.integers(4, 40)
        y0, z0 = 128 - rng.integers(4, 40), 128 - rng.integers(4, 40)
        obl.append(Leaf(((int(c - w), int(c + w)), (int(y0), int(128 + rng.integers(4, 40))), (int(z0), int(128 + rng.integers(4, 40)))), s))
    T['random12'] = Node(*obl)
    T['depth2'] = Node(Node(*leaves_at([10, 100, 180], [0, 1, 2])), Node(*leaves_at([40, 60, 140], [3, 4, 5])))
    T['depth2s'] = Node(Node(*leaves_at([140, 40, 60], [0, 1, 2])), Node(*leaves_at([180, 10, 100], [3, 4, 5])))
    T['depth3'] = interleave(3, 2, [10 + 20 * i for i in range(8)])
    T['depth4'] = interleave(4, 2, [8 + 14 * i for i in range(16)])
    T['wide3'] = interleave(2, 3, [10 + 20 * i for i in range(9)])
    T['deep3w'] = interleave(3, 3, [8 + 9 * i for i in range(27)])
    T['mix'] = Node(Leaf(X(70), 0), Node(Leaf(X(30), 1), Leaf(X(130), 2)), Leaf(X(100), 3), Leaf(X(10), 4), Node(Leaf(X(50), 5), Leaf(X(160), 6)))
    T['runs'] = Node(Leaf(X(100, 10), 0, 1, 2), Leaf(X(40, 10), 3, 4), Leaf(X(160, 10), 5))
    # fewer children
    for n in (1, 2, 3, 4, 5, 6, 7, 9, 11):
        order = list(np.random.default_rng(100 + n).permutation(n))
        T['n%02d' % n] = Node(*[Leaf(X(pos[p], 10), s) for s, p in enumerate(order)])
    T['chain'] = Node(Node(Node(Node(Node(*leaves_at([100, 40], [0, 1]))))))
    T['single_inner'] = Node(Node(*leaves_at([90, 30, 150], [0, 1, 2])), Leaf(X(60), 3))
    T['one_leaf_inner'] = Node(Node(Leaf(X(120), 0)), Node(Leaf(X(40), 1)), Node(Leaf(X(80), 2)))
    return T


def selftest(files):
    n = 0
    for f in files:
        d = open(f, 'rb').read()
        if not struct.unpack_from('<I', d, 0xa0)[0]:
            continue
        for off in gas.walk(d):
            b = d[off:off + 128]
            q, par, ch = struct.unpack_from('<Qii', b, 0x10)
            slots = [b[0x20 + 8 * s: 0x28 + 8 * s] for s in range(12)]
            used = [s for s in slots if s != EMPTY]
            assert encode_node(b[0], b[1:4], struct.unpack_from('<3f', b, 4), q & ((1 << 44) - 1), q >> 60, par, ch, used) == b, (f, hex(off))
            n += 1
    print('selftest: %d OptiX custom nodes re-encoded byte identical' % n)


if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        selftest(sys.argv[2:])
    else:
        R = rays()
        out = dict(model='depth first; children by entry distance (clamped to tmin), ties by slot', trees={})
        for name, t in all_trees().items():
            nodes, recs = compile_tree(t)
            out['trees'][name] = dict(nodes=len(nodes), records=len(recs), seq=[predict(t, r) for r in R])
        open(sys.argv[2], 'x').write(json.dumps(out, separators=(',', ':')) + '\n')
        T = all_trees()
        alt = {'slot order': ('slot', True), 'ties by reverse slot': ('entry_then_revslot', True), 'unclamped entry': ('rawentry_then_slot', True),
               'exit distance': ('exit', True), 'box centre': ('centre', True), 'global best first': ('entry_then_slot', False)}
        for a, (key, df) in alt.items():
            diff = sum(predict(t, r, key, df) != out['trees'][n]['seq'][i] for n, t in T.items() for i, r in enumerate(R))
            print('%-22s differs from the prediction on %d of %d (tree, ray) pairs' % (a, diff, len(T) * len(R)))
        print(len(T), 'trees; max records', max(v['records'] for v in out['trees'].values()), 'max candidates', max(len(s) for v in out['trees'].values() for s in v['seq']))
