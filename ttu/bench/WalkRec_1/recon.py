"""Traversal reconstruction from session words vs a CPU walk (predictions: model/predictions_walkrec.md, Task 1). CPU only.

    recon.py SET WORDS.npz [--first N] [--out FILE]     SET uni | porto; the tree is /dev/shm/walkrec/gas_SET.bin (OptiX's GAS of the same scene, node for node equal to the run's)

Words per session (13): [0] candidate flag, [2] low 6 bits = records in the candidate run, [3],[4] = record address / 8 (low, high), then four pending pairs (lo, hi):
  leaf header (hi bit 28)  lo = record address / 8; items after it (hi >> 16 == 0x0050): count = hi bits 14:11, record = header + signed 11 bit offset (hi bits 10:0)
  node entry (hi >> 16 & 0xff == 0x48): lo = node address / 128 (low 32 bits), cursor = hi bits 15:10 (16 = none, else the slot of the last child taken), bit 31 of the FIRST pair's hi = climb flag (F524).
The reconstruction uses the words and the tree bytes only: leaves returned = candidates mapped to slots; nodes = named node entries and the ancestors of every returned slot.
The CPU walk uses the query point: depth first, children in slot order (F528), exact test on the decoded boxes."""
import json, struct, sys
import numpy as np


class Tree:
    def __init__(self, path):
        g = open(path, 'rb').read(); self.g = g
        root = struct.unpack_from('<Q', g, 0x20)[0]; self.nn = struct.unpack_from('<I', g, 0x58)[0]; self.ro = struct.unpack_from('<I', g, 0xa0)[0]
        self.off = [root]; self.idx = {root: 0}; self.par = [-1]; self.pslot = [-1]; self.slots = []    # slots[n]: list of (s, kind 'n'/'l', target, lo, hi, prims)
        i = 0; self.nslot = 0
        while i < len(self.off):
            o = self.off[i]; org = struct.unpack_from('<3f', g, o + 4); rel = struct.unpack_from('<i', g, o + 0x1c)[0]; k = 0; L = []
            for s in range(12):
                b = g[o + 0x20 + 8 * s:o + 0x28 + 8 * s]
                if b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0: continue
                u = [2.0 ** (g[o + 1 + a] - 135) for a in range(3)]
                lo = np.array([org[a] + b[2 * a] * u[a] for a in range(3)], np.float32); hi = np.array([org[a] + (b[2 * a + 1] + 1) * u[a] for a in range(3)], np.float32)
                if b[7] == 0:
                    c = o + 128 * (rel + k); k += 1; self.idx[c] = len(self.off); self.par.append(i); self.pslot.append(s); self.off.append(c); L.append((s, 'n', self.idx[c], lo, hi, 0, np.array(u)))
                else:
                    L.append((s, 'l', -1, lo, hi, b[7] & 0x3f, np.array(u)))
            self.slots.append(L); i += 1
        assert len(self.off) == self.nn, (len(self.off), self.nn)
        # leaf slot ids and record starts in DFS preorder (children in slot order; every node's leaf slots when the node is entered), as the answers confirm (F652)
        self.lid = {}; self.start = []; self.slot_node = []; self.slot_prims = []; self.slot_box = []; rec = 0; st = [0]
        while st:
            n = st.pop(); ch = []
            for (s, kind, t, lo, hi, pr, u) in self.slots[n]:
                if kind == 'l':
                    self.lid[(n, s)] = len(self.start); self.start.append(rec); rec += pr; self.slot_node.append(n); self.slot_prims.append(pr); self.slot_box.append((lo, hi, u))
                else: ch.append(t)
            st.extend(reversed(ch))
        self.rec2slot = {r: i for i, r in enumerate(self.start)}; self.nrec = rec
        self.lids = {}   # (node, slot) -> id, for pending expansions
        for n in range(len(self.off)):
            self.lids[n] = [(s, kind, t, self.lid.get((n, s)), lo, hi) for (s, kind, t, lo, hi, pr, u) in self.slots[n]]

    def hits(self, n, p):
        out = []
        for (s, kind, t, lid, lo, hi) in self.lids[n]:
            if (p >= lo).all() and (p <= hi).all(): out.append((s, kind, t, lid))
        return out

    def walk(self, p):
        """CPU walk: (leaf slot ids in order, node indexes in order of entry)"""
        leaves, nodes, st = [], [], [('n', 0)]
        while st:
            k, v = st.pop()
            if k == 'l': leaves.append(v); continue
            nodes.append(v); h = self.hits(v, p)
            for (s, kind, t, lid) in reversed(h): st.append(('n', t) if kind == 'n' else ('l', lid))
        return leaves, nodes

    def expand(self, n, p, after):
        """leaf slot ids of node n's subtree in visit order, children after slot `after` (16 = all)"""
        out = []
        for (s, kind, t, lid) in self.hits(n, p):
            if after != 16 and s <= after: continue
            out += self.expand(t, p, 16) if kind == 'n' else [lid]
        return out

    def ancestors(self, n):
        a = []
        while n >= 0: a.append(n); n = self.par[n]
        return a[::-1]


def decode_session(T, a, gas, p):
    """words of one session -> (candidate slot or None, pending leaf slot ids from the list, node entries [(node, cursor)], climb flag, list of listed leaf slots, errors)"""
    cand = None
    if a[0]:
        r = (((a[4] << 32) | a[3]) * 8 - gas - T.ro) // 8
        cand = T.rec2slot.get(r)
        if cand is None or (a[2] & 63) != T.slot_prims[cand]: cand = ('bad', r, a[2] & 63)
    base = None; leaves = []; nodes = []; climb = (a[6] >> 31) & 1 if (a[5] or a[6]) else 0
    for k in (5, 7, 9, 11):
        lo, hi = int(a[k]), int(a[k + 1])
        if not (lo or hi): continue
        if hi & 0x10000000: base = (((int(a[4]) << 32) | lo) * 8 - gas - T.ro) // 8
        elif hi >> 16 == 0x0050:
            o = hi & 0x7ff; o -= 0x800 if o & 0x400 else 0; r = base + o; s = T.rec2slot.get(r)
            leaves.append(s if s is not None else ('bad', r)); 
        elif (hi >> 16) & 0xff == 0x48:
            offn = (((lo << 7) - (gas & ((1 << 39) - 1))) % (1 << 39)); n = T.idx.get(offn); nodes.append((n if n is not None else ('bad', offn), (hi >> 10) & 0x3f))
        else: nodes.append((('bad', hex(hi)), 0))
    return cand, leaves, nodes, climb


def main():
    set_, wf = sys.argv[1], sys.argv[2]; first = int(sys.argv[sys.argv.index('--first') + 1]) if '--first' in sys.argv else None
    T = Tree('/dev/shm/walkrec/gas_%s.bin' % set_)
    z = np.load(wf); W, off, gases = z['words'], z['off'], z['gas']
    rays = np.fromfile({'uni': '/dev/shm/sessx/pool.rays', 'porto': '/dev/shm/walkrec/porto.rays'}[set_], '<f4').reshape(-1, 8)
    nq = len(off) - 1 if first is None else first
    res = []
    for q in range(nq):
        w = W[off[q]:off[q + 1]]; gas = int(gases[q]); p = rays[q, :3].astype(np.float32)
        A = [[int(x) for x in w[i:i + 13]] for i in range(0, len(w), 13)]
        Sc, Nc = T.walk(p)
        D = [decode_session(T, a, gas, p) for a in A]
        Sw = [d[0] for d in D if d[0] is not None]
        bad = sum(1 for s in Sw if isinstance(s, tuple)) + sum(1 for d in D for s in d[1] if isinstance(s, tuple) or s is None) + sum(1 for d in D for n, c in d[2] if isinstance(n, tuple))
        res.append(dict(q=q, sess=len(A), Sw=Sw, Sc=Sc, Nc=Nc, D=D, bad=bad, pt=p.astype(np.float64)))
    return T, res



def is_subseq(a, b):
    it = iter(b); return all(x in it for x in a)


def margin(T, lid, p):
    lo, hi, u = T.slot_box[lid]; m = np.maximum(lo.astype(np.float64) - p, p - hi.astype(np.float64)); return float(m.max()), float((np.maximum(m, 0) / u).max())


def remaining(T, d, p, rule):
    """pending leaf slot ids implied by one session's words (list items, node entry expansions in word order, then the climb from the last node entry)"""
    cand, leaves, nodes, climb = d
    out = list(leaves); last = None
    for n, cur in nodes:
        out += T.expand(n, p, cur); last = n
    if rule == 'climb' and climb:
        if last is None and leaves: last = T.slot_node[leaves[-1]]; first_after = None
        while last is not None and T.par[last] >= 0:
            out += T.expand(T.par[last], p, T.pslot[last]); last = T.par[last]
    return out


def analyze(T, res):
    n = len(res); C = {}; add = lambda k, v=1: C.__setitem__(k, C.get(k, 0) + v)
    add('queries', n)
    for r in res:
        Sw, Sc, p = r['Sw'], r['Sc'], r.get('p')
        add('sessions', r['sess']); add('slots_words', len(Sw)); add('slots_cpu', len(Sc)); add('bad_words', r['bad'])
        if Sw == Sc: cat = 'exact'
        elif is_subseq(Sc, Sw):
            ex = [s for s in Sw if s not in set(Sc)]; cat = 'extras_only'; r['extras'] = ex
        elif is_subseq(Sw, Sc): cat = 'missing_only'
        elif sorted(Sw) == sorted(Sc): cat = 'same_set_other_order'
        else: cat = 'other'
        r['cat'] = cat; add('cat_' + cat)
        if cat == 'extras_only':
            add('extra_slots', len(r['extras']))
            for s in r['extras']:
                m, mu = margin(T, s, r['pt']); add('extra_outside' if m > 0 else 'extra_inside')
        # nodes
        prod = []; seen = set()
        for s in Sw:
            for nd in T.ancestors(T.slot_node[s]):
                if nd not in seen: seen.add(nd); prod.append(nd)
        named = set(nd for d in r['D'] for nd, c in d[2] if not isinstance(nd, tuple))
        r['prod'] = prod
        Nc = r['Nc']; cp = [x for x in Nc if x in seen]
        add('nodes_cpu', len(Nc)); add('nodes_cpu_productive', len(cp)); add('nodes_words', len(prod) + len(named - seen))
        add('nodes_words_in_cpu', len([x for x in prod if x in set(Nc)]))
        add('node_order_equal_on_common', int(cp == [x for x in prod if x in set(cp)]))
        dead = [x for x in Nc if x not in seen]; add('dead_end_nodes', len(dead)); add('dead_end_named_in_words', len([x for x in dead if x in named]))
        add('climb_sessions', sum(d[3] for d in r['D']))
        # pending state per session against what the unit returned afterwards
        for k, d in enumerate(r['D']):
            truth = Sw[k + 1:] if d[0] is not None else []
            if d[0] is None: truth = []
            for rule in ('list', 'climb'):
                got = remaining(T, d, r['pt'], rule); add('state_%s_ok' % rule, int(got == truth)); 
            add('state_sessions')
        r['state_ok'] = all(remaining(T, d, r['pt'], 'climb') == (Sw[k + 1:] if d[0] is not None else []) for k, d in enumerate(r['D']))
        add('state_rays_ok', int(r['state_ok']))
        for k, d in enumerate(r['D']):    # listed leaf items alone against the leaves the unit returned next
            truth = Sw[k + 1:] if d[0] is not None else []
            add('items_sessions'); add('items_prefix_ok', int(d[1] == truth[:len(d[1])]))
            for nd, cu in d[2]:
                add('named_entries'); add('named_in_own_cpu_walk', int(nd in set(r['Nc'])))
        if cat == 'exact': add('exact_state_rays_ok', int(r['state_ok']))
    return C


if __name__ == '__main__':
    T, res = main()
    C = analyze(T, res)
    for k, v in C.items(): print(k, v)
