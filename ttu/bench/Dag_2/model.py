"""Dag_2 CPU models (no GPU): what a ray is offered on an edited OptiX tree under three readings of the unit. Private output only (structure, no node bytes).
Nodes are named by ORDINAL PATH (internal child ordinals from the root), the same in every process; leaf slot visits are named by (owner path, slot) of the record they return.
    A repeat   : depth first over the edited graph, every edge followed (a shared node is entered once per parent that reaches it)
    B dedupe   : every node entered once
    C stored   : stackless walk that climbs through the STORED parent of a node (the original parent, F664: entries hold node + slot of the last child taken) and resumes after the child's ordinal under it
The order of children is slot order; only multisets and counts are compared with the unit (sessions order is not predicted)."""
import os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5')); sys.path.insert(0, os.path.join(HERE, '..', 'Dag_1'))
import gas, edit as E  # noqa: E402


class Tree:
    def __init__(self, d, pokes=()):
        """d = dump (unedited, any process); pokes = [(offset, int32)] applied to a copy (offsets of THIS dump)."""
        self.d0 = d; self.e = E.apply(d, list(pokes)); W = E.tree(d); self.W = W
        self.root = struct.unpack_from('<Q', d, 0x20)[0]
        self.path = {}; self.off = {}
        for o in W:
            p = E.opath(d, W, o); self.path[o] = p; self.off[p] = o
        # stored parent and ordinal (unedited tree)
        self.par = {o: W[o]['parent'] for o in W}
        # slots of every node in the unedited tree: leaf slots (slot, prims, box), internal slots in order; boxes in float64
        self.leaf = {}; self.kid = {}
        for o, n in W.items():
            L, K = [], []
            for s, kind, c, box in n['slots']:
                B = np.array(box, float)
                if kind == 'leaf': L.append((s, c & 0x3f, B))
                else: K.append((s, B))
            self.leaf[o] = L; self.kid[o] = K
        # record index of every leaf slot (DFS preorder, node's leaf slots first, then children in slot order) and the bias of the base word
        self.rec = {}; r = 0; st = [self.root]
        while st:
            o = st.pop()
            for s, pr, B in self.leaf[o]: self.rec[(o, s)] = r; r += pr
            st.extend(reversed(self.first_children(d, o)))
        self.base0 = {o: struct.unpack_from('<i', d, o + 0x10)[0] for o in W}
        o1 = next(o for o in W if self.leaf[o]); self.bias = self.base0[o1] - self.rec[(o1, self.leaf[o1][0][0])]
        self.owner = {r_: k for k, r_ in self.rec.items()}
        assert all(self.base0[o] - self.bias == self.rec[(o, self.leaf[o][0][0])] for o in W if self.leaf[o]), 'base word is not the record index of the first leaf slot'

    def first_children(self, img, o):
        n = len(self.kid[o]); f = o + 0x80 * struct.unpack_from('<i', img, o + 0x1c)[0]
        return [f + 0x80 * k for k in range(n)]

    def children(self, o): return self.first_children(self.e, o)

    def cum(self, o, s):
        c = 0
        for s2, pr, B in self.leaf[o]:
            if s2 == s: return c
            c += pr

    def records(self, o):
        """leaf slot visits of node o in the EDITED image: [(record index, prims)] in slot order"""
        b = struct.unpack_from('<i', self.e, o + 0x10)[0] - self.bias
        return [(b + self.cum(o, s), pr) for s, pr, B in self.leaf[o]]

    @staticmethod
    def hit(B, o, d):
        z = d == 0
        if (z & ((o < B[:, 0]) | (o > B[:, 1]))).any(): return False
        nz = ~z
        if not nz.any(): return True
        t0 = (B[nz, 0] - o[nz]) / d[nz]; t1 = (B[nz, 1] - o[nz]) / d[nz]
        return max(np.minimum(t0, t1).max(), 0) <= np.maximum(t0, t1).min()

    def walk(self, o_, d_, model, cap=3000):
        """returns (list of offered record indices (with multiplicity, visit order), nodes entered (list of paths), status 'ok'|'cap')"""
        o_ = np.asarray(o_, float); d_ = np.asarray(d_, float); out = []; nodes = []
        def enter(n):
            nodes.append(self.path[n]); out.extend(r for (r, pr), (s, p2, B) in zip(self.records(n), self.leaf[n]) if self.hit(B, o_, d_))
            return [c for c, (s, B) in zip(self.children(n), self.kid[n]) if self.hit(B, o_, d_)]
        if model in ('A', 'B'):
            seen = set(); st = [self.root]
            while st:
                if len(nodes) >= cap: return out, nodes, 'cap'
                n = st.pop()
                if model == 'B' and n in seen: continue
                seen.add(n); st.extend(reversed(enter(n)))
            return out, nodes, 'ok'
        # C: stackless, stored parent
        cur = self.root; H = {cur: enter(cur)}; i = {cur: 0}; steps = 0
        while True:
            steps += 1
            if steps > 4 * cap: return out, nodes, 'cap'
            if i[cur] < len(H[cur]):
                c = H[cur][i[cur]]; i[cur] += 1
                if len(nodes) >= cap: return out, nodes, 'cap'
                cur = c; H[cur] = enter(cur); i[cur] = 0; continue
            if cur == self.root: return out, nodes, 'ok'
            p = self.par[cur]; ordn = (cur - (p + 0x80 * struct.unpack_from('<i', self.d0, p + 0x1c)[0])) // 0x80   # ordinal under the STORED parent
            if p not in H: H[p] = [c for c, (s, B) in zip(self.first_children(self.d0, p), self.kid[p]) if self.hit(B, o_, d_)]
            kids0 = self.first_children(self.d0, p); H[p] = [c for c, (s, B) in zip(self.children(p), self.kid[p]) if self.hit(B, o_, d_)]
            # resume after ordinal `ordn` among the hit children of p (by ordinal)
            ords = [kids0.index(c) if c in kids0 else -1 for c in H[p]] if False else [k for k, (s, B) in enumerate(self.kid[p]) if self.hit(B, o_, d_)]
            i[p] = sum(1 for k in ords if k <= ordn); cur = p
