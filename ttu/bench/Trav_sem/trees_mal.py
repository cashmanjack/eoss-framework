"""The two approved malformed classes (2026-12-03): slot gaps, and a child box outside the box its parent declares. No DAGs, no cycles: every node and
record is still used exactly once. Rays and predictions. No GPU.

    trees_mal.py predict OUT.json"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import trees
from trees import Leaf, Node, X, W_, slab

POS = [20 + 20 * i for i in range(12)]


def at(n_slots, items):
    k = [None] * n_slots
    for s, c in items.items():
        k[s] = c
    return k


def binary(depth, xs, slots_by_level):
    """Like trees.interleave(depth, 2, xs) but the two children of a node at level L sit in slots slots_by_level[L]."""
    lab = [0]

    def rec(level, index):
        if level == depth:
            l = lab[0]; lab[0] += 1
            return Leaf(X(xs[index], 3), l)
        s = slots_by_level[level]
        return Node(*at(max(s) + 1, {s[c]: rec(level + 1, index + c * len(s) ** level) for c in range(len(s))}))
    return rec(0, 0)


def gap_trees():
    T = {}
    T['g_flat'] = Node(*at(12, {s: Leaf(X(POS[p], 10), l) for l, (s, p) in enumerate([(0, 2), (2, 0), (5, 4), (7, 1), (11, 3)])}))
    T['g_first'] = Node(*at(7, {3 + i: Leaf(X(POS[p], 10), i) for i, p in enumerate((2, 0, 3, 1))}))
    T['g_ties'] = Node(*at(10, {s: Leaf(X(100, w), l) for l, (s, w) in enumerate([(1, 40), (4, 10), (6, 60), (9, 20)])}))
    T['g_two'] = Node(*at(8, {1: Node(*at(4, {1: Leaf(X(100), 0), 3: Leaf(X(20), 1)})), 3: Leaf(X(60), 2),
                            4: Node(*at(4, {0: Leaf(X(140), 3), 3: Leaf(X(40), 4)})), 7: Node(*at(3, {2: Leaf(X(80), 5)}))}))
    T['g_depth4'] = binary(4, [8 + 14 * i for i in range(16)], [(3, 9), (1, 11), (5, 6), (2, 7)])
    T['g_wide3'] = binary(3, [8 + 9 * i for i in range(27)], [(2, 5, 10), (1, 4, 11), (0, 6, 9)])
    return T


def B(x0, x1, y=(96, 160), z=(96, 160)):
    return ((x0, x1), y, z)


def outside_trees():
    T = {}
    # a leaf sticking out of its parent's box in +y
    T['o_partial'] = Node(Node(Leaf(X(40), 0), Leaf(B(120, 125, y=(96, 224)), 1), box=B(40, 125)), Leaf(X(80), 2), Leaf(X(200), 3))
    # a child wholly outside its parent, further along x than a sibling of the parent
    T['o_after'] = Node(Node(Leaf(X(30), 0), Leaf(X(150), 1), box=B(20, 60)), Leaf(X(90), 2), Leaf(X(200), 3))
    # a child wholly outside its parent, nearer along x than the parent
    T['o_before'] = Node(Node(Leaf(X(20), 0), Leaf(X(180), 1), box=B(150, 195)), Leaf(X(90), 2))
    # a child off to the side: a ray at y = 4 meets the child and misses the parent
    T['o_side'] = Node(Node(Leaf(B(40, 45, y=(176, 224)), 0), Leaf(X(60), 1), box=B(40, 70)), Leaf(X(100), 2))
    # an inner node outside its parent
    T['o_inner'] = Node(Node(Node(Leaf(X(150), 0), Leaf(X(170), 1)), Leaf(X(30), 2), box=B(20, 60)), Leaf(X(90), 3))
    # three levels whose declared boxes have nothing to do with their contents (deep: resume words and climbing are needed)
    px = [8 + 9 * i for i in range(27)]
    lab, pos = [0], [100, 20, 180, 60, 220, 140]

    def rec(level, index):
        if level == 3:
            l = lab[0]; lab[0] += 1
            return Leaf(X(10 + 20 * index, 3), l)
        kids = [rec(level + 1, index + c * 2 ** level) for c in range(2)]
        if level == 0:
            return Node(*kids)
        p = pos[(level - 1) * 2 + (index >> (level - 1) & 1)] + (index & 1) * 7
        return Node(*kids, box=B(p, p + 3))
    T['o_shuffle'] = rec(0, 0)
    return T


def rays_out():
    R = []
    add = lambda o, d, tmin=0.0, tmax=1e16: R.append((tuple(o), tmin, tuple(np.array(d, float) / np.linalg.norm(d)), tmax))
    for sx in (1, -1):
        for y, z in ((0, 0), (4, 0), (-4, 0), (0, 1), (0, -1), (0.5, 0.25)):
            add((-10 * sx, y, z), (sx, 0, 0))
    for k in (45, 95, 135, 175):
        add((W_(k), 0, 0), (1, 0, 0)); add((W_(k), 0, 0), (-1, 0, 0))
    for k in (32, 42, 122, 152, 182):
        add((W_(k), -10, 0), (0, 1, 0))
    add((-10, 0, 0), (1, 0, 0), tmin=W_(70) + 10); add((-10, 0, 0), (1, 0, 0), tmin=W_(160) + 10)
    add((-10, 0, 0), (1, 0, 0), tmax=W_(100) + 10); add((-10, 0, 0), (1, 0, 0), tmax=W_(50) + 10)
    add((-10, -.4, .3), (1, .04, -.03)); add((10, .4, -.3), (-1, -.04, .03)); add((-10, -6, 0), (1, .5, 0))
    assert len(R) == 32
    return R


def predict_variant(root, ray, how):
    """how = 'own': the F520 rule applied node by node (a child is tested on its own box only: the prediction).
    'clip': a child is also required to meet every ancestor's box (interval intersected down the path).  'flat': declared inner boxes ignored."""
    if how == 'own':
        return trees.predict(root, ray)
    out = []

    def hit(c, lo, hi):
        h = slab(c.box, ray)
        if h is None:
            return None
        a, b = max(h[0], lo), min(h[2], hi, ray[3])
        return (a, b) if a <= b else None

    def rec(n, lo, hi):
        got = []
        for s, c in enumerate(n.kids):
            if c is None:
                continue
            if how == 'clip':
                h = hit(c, lo, hi)
            else:
                h = hit(Leaf(union(c), 0) if isinstance(c, Node) else c, -1e30, 1e30)
            if h is not None:
                got.append((h[0], s, c, h))
        for _, _, c, h in sorted(got, key=lambda x: x[:2]):
            if isinstance(c, Node):
                rec(c, *(h if how == 'clip' else (-1e30, 1e30)))
            else:
                out.extend(c.labels)

    def union(n):
        k = [union(c) if isinstance(c, Node) else c.box for c in n.kids if c is not None]
        return tuple((min(b[a][0] for b in k), max(b[a][1] for b in k)) for a in range(3))
    rec(root, -1e30, 1e30)
    return out


if __name__ == '__main__':
    out = dict(model='depth first; each child tested on its OWN box (no clipping by the parent); order by clamped entry, ties by actual slot; empty slots skipped', trees={})
    for kind, T, R in (('gaps', gap_trees(), trees.rays()), ('outside', outside_trees(), rays_out())):
        for name, t in T.items():
            nodes, recs = trees.compile_tree(t)
            seq = [trees.predict(t, r) for r in R]
            e = dict(kind=kind, nodes=len(nodes), records=len(recs), seq=seq)
            if kind == 'outside':
                for how in ('clip', 'flat'):
                    e['differs_' + how] = sum(predict_variant(t, r, how) != s for r, s in zip(R, seq))
            out['trees'][name] = e
            print(name, 'nodes', len(nodes), 'records', len(recs), 'max candidates', max(map(len, seq)), {k: v for k, v in e.items() if k.startswith('differs')})
    open(sys.argv[2], 'x').write(json.dumps(out, separators=(',', ':')) + '\n')
