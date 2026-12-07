"""NOTE: Unit.run (session simulator with a 3 entry list) FAILS its own control (extra records on unedited rays; my list rule is wrong), do not use it; Unit.hits/after/climb_step are used by decode_dag.py.
Dag_3 (CPU only): session level model of the traversal unit on an EDITED tree, with a 3 entry pending list and a climb through the STORED parent (F524, F664, F665, F669).
Entries: ('L', record, prims, slot_of_node) leaf slot; ('N', node, cursor) node (cursor 16 = fresh, else the slot of the last child taken). Children are taken in (entry distance, slot) order.
Per session: expand the list in order until a leaf slot is reached (that is the candidate), then the new list = the first CAP entries of (rest of the stream + climb from the last node entry of the list),
and what lies beyond the list is DROPPED: it is only recovered by the climb from the last node entry (stored parent +0x18, stored slot, the children after that slot).
CAP and the flag rule are parameters: flag 'over' (climb only if something was cut), 'always' (climb always from the last node entry).   Private output only (counts)."""
import os, sys, struct
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Dag_2')); sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5')); sys.path.insert(0, os.path.join(HERE, '..', 'Dag_1'))
import model as M, edit as E  # noqa: E402


def tin(B, o, d):
    """entry distance of a box for a ray (None = missed); tmin 0"""
    z = d == 0
    if (z & ((o < B[:, 0]) | (o > B[:, 1]))).any(): return None
    lo, hi = 0.0, 1e30
    for a in range(3):
        if d[a] == 0: continue
        t0 = (B[a, 0] - o[a]) / d[a]; t1 = (B[a, 1] - o[a]) / d[a]
        lo = max(lo, min(t0, t1)); hi = min(hi, max(t0, t1))
    return lo if lo <= hi else None


def traw(B, o, d):
    """entry distance of a box along the ray WITHOUT the hit test (slab entry only, clamped at 0)"""
    lo = 0.0
    for a in range(3):
        if d[a] == 0: continue
        t0 = (B[a, 0] - o[a]) / d[a]; t1 = (B[a, 1] - o[a]) / d[a]; lo = max(lo, min(t0, t1))
    return lo


class Unit:
    def __init__(self, T, cap=3, flag='over'):
        self.T, self.cap, self.flag = T, cap, flag
        self.slot = {o: (n['path'][-1] if n['path'] else None) for o, n in T.W.items()}   # stored slot in the stored parent

    def hits(self, n, o, d):
        """hit slots of node n in the EDITED image, as sorted [(t, slot, entry)]"""
        T = self.T; out = []
        for (s, pr, B), (rec, pr2) in zip(T.leaf[n], T.records(n)):
            t = tin(B, o, d)
            if t is not None: out.append((t, s, ('L', rec, pr, n)))
        for (s, B), c in zip(T.kid[n], T.children(n)):
            t = tin(B, o, d)
            if t is not None: out.append((t, s, ('N', c, 16)))
        return sorted(out, key=lambda x: (x[0], x[1]))

    def after(self, n, s, o, d):
        """entries of node n after slot s in distance order (s may be a slot the ray misses: use its box)"""
        T = self.T; box = {sl: B for sl, B in [(a, b) for a, _, b in T.leaf[n]] + [(a, b) for a, b in T.kid[n]]}
        ts = tin(box[s], o, d) if s in box else None
        if ts is None and os.environ.get('MISSRULE', 'raw') == 'end': return []
        if ts is None and s in box and os.environ.get('MISSRULE', 'raw') == 'raw': ts = traw(box[s], o, d)
        key = (ts if ts is not None else -1, s)
        return [e for t, sl, e in self.hits(n, o, d) if (t, sl) > key]

    def climb_step(self, anchor, o, d):
        """continue above `anchor` (a node): children of its stored parent after its stored slot. returns (entries, new anchor) or None"""
        p = self.T.par[anchor]
        if p is None: return None
        return self.after(p, self.slot[anchor], o, d), p

    def run(self, o, d, maxs=600):
        o = np.asarray(o, float); d = np.asarray(d, float); T = self.T
        Q = [('N', T.root, 16)]; anchor = None; cands = []; ses = 0; noanchor = 0; cut = 0; climbed = 0
        while ses < maxs:
            ses += 1
            got = None
            while got is None:
                if not Q:
                    s = self.climb_step(anchor, o, d) if anchor is not None else None
                    if s is None: return cands, ses, 'done', (noanchor, cut, climbed)
                    Q, anchor = s[0], s[1]; climbed += 1; continue
                e = Q.pop(0)
                if e[0] == 'L': got = e
                else:
                    n, cur = e[1], e[2]
                    if cur == 16: Q = [x for _, _, x in self.hits(n, o, d)] + Q
                    else: Q = self.after(n, cur, o, d) + Q
            cands.append(got[1:3])
            # new list: first cap entries of (Q + climb from anchor)
            while len(Q) <= self.cap and anchor is not None:
                s = self.climb_step(anchor, o, d)
                if s is None: anchor = None; break
                if not s[0] and True: anchor = s[1]; continue
                Q = Q + s[0]; anchor = s[1]
            L = Q[:self.cap]; rest = len(Q) > self.cap or anchor is not None
            nodes = [i for i, e in enumerate(L) if e[0] == 'N']
            if rest and not nodes: noanchor += 1; L = Q   # no anchor: keep everything (model gap, counted)
            elif rest: cut += 1
            if nodes and (rest or self.flag == 'always'):
                last = L[nodes[-1]]; anchor = last[1] if last[0] == 'N' else None
            elif not rest: anchor = None
            Q = list(L)
        return cands, ses, 'cap', (noanchor, cut, climbed)
