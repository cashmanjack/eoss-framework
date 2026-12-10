"""Layout_1: how OptiX lays a GAS out in memory. CPU only, on dumps made by dump.cu. Counts only, no node bytes are printed.
    /usr/bin/python3 analyze.py DIR OUT.json [name ...]
Node = 128 bytes (model/results_bvh_spec.md): +0x10 signed byte offset to the first leaf data of the node, +0x1c first internal child (128 byte units), +0x20 twelve 8 byte slots.
Reports: signed strides parent -> child group and node -> leaf data; node order in memory against BFS and DFS order; child slot order against position; and, for sample rays
(triangles: camera and random rays, closest hit found by decoding the visited blocks; custom boxes: zero length queries at random data points), the distinct memory regions touched
under the real layout and under relayouts (DFS, BFS, random node order)."""
import json, os, struct, sys, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'BVH_7'))
import blk   # noqa: E402

SIZES = [256, 1024, 4096, 65536, 2 << 20]


class Tree:
    def __init__(s, path):
        s.d = np.memmap(path, dtype=np.uint8, mode='r'); s.raw = s.d
        d = s.d; s.meta = json.load(open(path + '.json')); s.tri = bool(s.meta['triangles']); s.base = s.meta['address']
        s.leafsec = int(d[0x10:0x18].view('<u8')[0]); root = int(d[0x20:0x28].view('<u8')[0]); s.n = n = int(d[0x58:0x5c].view('<u4')[0]); s.root = root
        N = d[root:root + 128 * n].reshape(n, 128); s.N = N
        w = np.frombuffer(N.tobytes(), '<i4').reshape(n, 32)
        s.org = np.frombuffer(N[:, 4:16].tobytes(), '<f4').reshape(n, 3).astype(np.float64)
        unit = 2.0 ** (N[:, 1:4].astype(np.float64) - 135)
        S = N[:, 32:128].reshape(n, 12, 8)
        s.used = ~((S[:, :, 4] == 255) & (S[:, :, 5] == 0) & (S[:, :, 6] == 0) & (S[:, :, 7] == 0))
        s.type = S[:, :, 7].astype(np.int64)
        s.lo = s.org[:, None, :] + S[:, :, [0, 2, 4]].astype(np.float64) * unit[:, None, :]
        s.hi = s.org[:, None, :] + (S[:, :, [1, 3, 5]].astype(np.float64) + 1) * unit[:, None, :]
        s.w10 = w[:, 4].astype(np.int64); s.w14 = w[:, 5].astype(np.int64) & 0xffffffff; s.w1c = w[:, 7].astype(np.int64)
        s.internal = s.used & (s.type == 0); s.leaf = s.used & (s.type != 0)
        s.nint = s.internal.sum(1); s.nleaf = s.leaf.sum(1)
        # child node index of each internal slot (contiguous from +0x1c, in slot order)
        rank = np.cumsum(s.internal, axis=1) - 1
        s.child = np.where(s.internal, np.arange(n)[:, None] + s.w1c[:, None] + rank, -1)
        kids = s.child[s.internal]
        assert len(kids) == n - 1 and len(np.unique(kids)) == n - 1 and kids.min() >= 0 and kids.max() < n and not (kids == 0).any(), 'not a tree under this reading'
        s.parent = np.full(n, -1); s.parent[kids] = np.nonzero(s.internal)[0]

    def leaf_windows(s):
        """per leaf slot (node, slot): the byte offsets (in the GAS) of the leaf data it covers, as a (first, last) block pair; triangle trees only."""
        n = s.n; first = np.zeros((n, 12), np.int64); last = np.zeros((n, 12), np.int64)
        hasleaf = np.nonzero(s.nleaf)[0]
        cb = s.root + 128 * hasleaf + s.w10[hasleaf]; ct = (s.w14[hasleaf] >> 24) & 15
        assert ((cb >= s.leafsec) & (cb < len(s.d)) & (cb % 128 == 0)).all(), 'first leaf block outside the leaf section'
        cur_b = cb.copy(); cur_t = ct.copy()
        for k in range(12):
            m = s.leaf[hasleaf, k]; t = s.type[hasleaf, k]; adv = t & 7; end = (t >> 3) & 15
            nb = cur_b + 128 * adv; full = end == 15
            # the slot covers [cursor, (nb, end)); the last block read is nb unless the slot ends at reference 0 of it
            lb = np.where(full | (end > 0), nb, np.maximum(cur_b, nb - 128))
            first[hasleaf[m], k] = cur_b[m]; last[hasleaf[m], k] = lb[m]
            cur_b = np.where(m, np.where(full, nb + 128, nb), cur_b); cur_t = np.where(m, np.where(full, 0, end), cur_t)
        assert last.max() < len(s.d)
        return first, last


def hist(v):
    """signed log2 byte buckets"""
    v = np.asarray(v, np.int64); out = collections.OrderedDict()
    edges = [0, 128, 512, 1 << 10, 4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20, 1 << 40]
    names = ['<=128', '<=512', '<=1K', '<=4K', '<=16K', '<=64K', '<=256K', '<=1M', '<=4M', '<=16M', '<=64M', '<=256M', '>256M']
    out['negative'] = float((v < 0).mean()); out['zero'] = float((v == 0).mean())
    for a, b, nm in zip(edges, edges[1:], names): out[nm] = float(((np.abs(v) > a) & (np.abs(v) <= b)).mean())
    return out


def pct(v): return [float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)]


def orders(T):
    """BFS and DFS ranks of nodes (children in slot order)."""
    n = T.n; child = T.child
    bfs = np.zeros(n, np.int64); level = np.zeros(n, np.int64); frontier = np.array([0]); r = 0; L = 0; levels = []
    while len(frontier):
        bfs[frontier] = np.arange(r, r + len(frontier)); r += len(frontier); level[frontier] = L; levels.append(frontier)
        c = child[frontier]; frontier = c[c >= 0]; L += 1
    assert r == n
    pre = np.zeros(n, np.int64); order = []; st = [0]; kids = [None] * n
    rows, cols = np.nonzero(child >= 0); vals = child[rows, cols]
    starts = np.searchsorted(rows, np.arange(n + 1))
    while st:
        x = st.pop(); order.append(x); st.extend(vals[starts[x]:starts[x + 1]][::-1].tolist())
    pre[np.array(order)] = np.arange(n)
    return bfs, pre, level, levels


def layout_report(T, bfs, pre, level, levels):
    n = T.n; out = {}
    par = np.nonzero(T.nint)[0]; first = par + T.w1c[par]
    out['stride_child_group'] = hist(128 * T.w1c[par]); out['stride_child_group_pct'] = pct(128 * T.w1c[par])
    # leaf data
    hl = np.nonzero(T.nleaf)[0]
    node_off = T.root + 128 * hl
    if T.tri:
        w = T.w10[hl]
    else:
        # custom boxes: +0x10 is not an offset into a leaf block pool; report what it is
        w = T.w10[hl]
        o = np.argsort(w, kind='stable')
        refs = None
        out['custom_w10'] = dict(min=int(w.min()), max=int(w.max()), prims=T.meta['prims'], multiple_of_128=float((w % 128 == 0).mean()), distinct=int(len(np.unique(w))), nodes_with_leaves=int(len(hl)),
                                 lands_in_leaf_section=float((((node_off + w) >= T.leafsec) & ((node_off + w) < len(T.d))).mean()))
    if not T.tri:   # +0x10 = a per build bias + the index of the node's first primitive (F708); records are 8 bytes each from header +0xa0
        idx = w - w.min(); assert idx.max() < T.meta['prims'], 'custom +0x10 is not a primitive index'
        rec = int(T.d[0xa0:0xa4].view('<u4')[0]); out['custom_record_offset'] = rec
        w = rec + 8 * idx - node_off
    out['stride_leaf'] = hist(w); out['stride_leaf_pct'] = pct(w)
    out['leaf_within_4K'] = float((np.abs(w) <= 4096).mean())
    out['sections'] = dict(size=int(len(T.d)), nodes=int(n), node_bytes=int(128 * n), root=int(T.root), leaf_section=int(T.leafsec), leaf_section_after_nodes=bool(T.leafsec >= T.root + 128 * n),
                           internal_children_per_parent=float(T.nint[par].mean()), nodes_with_leaf_slots=int(len(hl)), slots_per_node=float(T.used.sum(1).mean()), levels=len(levels))
    # order in memory: child groups sorted by address; how often is the next group the one BFS / DFS would place next
    g_addr = np.argsort(first); parents_in_addr = par[g_addr]
    for name, rank in (('bfs', bfs), ('dfs', pre)):
        seq = np.argsort(rank[par]); pos = np.empty(n, np.int64); pos[par[seq]] = np.arange(len(par))
        p = pos[parents_in_addr]
        out['groups_adjacent_in_%s_order' % name] = float((np.diff(p) == 1).mean())
        out['rankcorr_address_%s' % name] = float(np.corrcoef(np.arange(n), rank)[0, 1])
        out['groups_within_64_of_%s' % name] = float((np.abs(p - np.arange(len(p))) <= 64).mean())
    # inside one level: does address follow the parents' BFS order, or the parents' position (Morton)?
    cen = np.zeros((n, 3)); cen[:] = T.org
    glo = cen[par].min(0); q = ((cen[par] - glo) / np.maximum(cen[par].max(0) - glo, 1e-30) * 1023).astype(np.int64); key = np.zeros(len(par), np.int64)
    for b in range(10):
        for a in range(3): key |= ((q[:, a] >> b) & 1) << (3 * b + a)
    rng = np.random.default_rng(5); per = []
    for L in range(len(levels)):
        sel = np.nonzero(level[par] == L)[0]
        if len(sel) < 200: continue
        seq = sel[np.argsort(first[sel])]; rk = lambda v: np.argsort(np.argsort(v))
        dist = np.linalg.norm(np.diff(cen[par[seq]], axis=0), axis=1); rnd = np.linalg.norm(cen[par[seq]] - cen[par[rng.permutation(seq)]], axis=1)
        per.append(dict(level=L, groups=int(len(sel)), corr_bfs=float(np.corrcoef(np.arange(len(seq)), rk(bfs[par[seq]]))[0, 1]), corr_morton=float(np.corrcoef(np.arange(len(seq)), rk(key[seq]))[0, 1]),
                        adjacent_group_distance_over_random=float(np.median(dist) / max(np.median(rnd), 1e-30))))
    out['within_level'] = per
    # do levels overlap in memory
    out['level_address_ranges'] = [[int(l.min()), int(l.max()), int(len(l))] for l in levels]
    out['nodes_below_an_earlier_level_end'] = float(np.mean(np.concatenate([levels[i] < levels[i - 1].max() for i in range(1, len(levels))]))) if len(levels) > 1 else 0.0
    return out


def slot_order(T):
    """is slot order spatial: consecutive internal (and all) used slots against random permutations of the same node."""
    rng = np.random.default_rng(1); cen = (T.lo + T.hi) / 2
    nodes = np.nonzero(T.used.sum(1) >= 3)[0]
    if len(nodes) > 40000: nodes = rng.choice(nodes, 40000, replace=False)
    out = {}
    for kind, mask in (('all_slots', T.used), ('internal_slots', T.internal), ('leaf_slots', T.leaf)):
        d_slot = d_rand = d_best = 0.0; asc = np.zeros(4); pairs = 0
        for x in nodes:
            c = cen[x][mask[x]]; k = len(c)
            if k < 3: continue
            lo, hi = c.min(0), c.max(0); q = ((c - lo) / np.maximum(hi - lo, 1e-30) * 255).astype(np.int64)
            key = np.zeros(k, np.int64)
            for b in range(8):
                for a in range(3): key |= ((q[:, a] >> b) & 1) << (3 * b + a)
            d_slot += np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
            d_rand += np.mean([np.linalg.norm(np.diff(c[rng.permutation(k)], axis=0), axis=1).sum() for _ in range(6)])
            for a in range(3): asc[a] += (np.diff(c[:, a]) > 0).sum()
            asc[3] += (np.diff(key) > 0).sum(); pairs += k - 1
        out[kind] = dict(path_over_random=float(d_slot / d_rand) if d_rand else None, ascending=dict(zip('x y z morton'.split(), (asc / max(pairs, 1)).tolist())), nodes=int(len(nodes)))
    return out


# ---------------- traversal and locality ----------------
def block_tris(T, off, cache):
    v = cache.get(off)
    if v is None:
        b = bytes(T.d[off:off + 128]); C = struct.unpack_from('<I', b, 124)[0]; nt = ((C >> 20) & 15) + 1
        ids, _ = blk.decode_ids(b, nt); uniq = []
        for i in ids:
            if i not in uniq: uniq.append(i)
        vs, _, pos = blk.decode_stream(b, 3 * len(uniq) - 1)
        tri = np.frombuffer(np.array(vs, np.uint32).tobytes(), '<f4').reshape(-1, 3, 3).astype(np.float64)
        v = cache[off] = tri
    return v


def hit_tris(o, d, tri, tmax):
    e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]; p = np.cross(d, e2); det = (e1 * p).sum(1)
    ok = det != 0; inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0); tv = o - tri[:, 0]; u = (tv * p).sum(1) * inv; q = np.cross(tv, e1); v = (q @ d) * inv; t = (e2 * q).sum(1) * inv
    m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < tmax)
    return float(t[m].min()) if m.any() else tmax


def trace(T, win, o, d, cache):
    """closest hit, children front to back. Returns (visited node indices in visit order, leaf block offsets)."""
    first, last = win; inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d); best = np.inf
    nodes = []; blocks = []; st = [(0.0, 0, 0, 0)]
    while st:
        t, kind, x, k = st.pop()
        if t > best: continue
        if kind == 1:
            for off in range(first[x, k], last[x, k] + 128, 128):
                blocks.append(off); best = hit_tris(o, d, block_tris(T, off, cache), best)
            continue
        nodes.append(x)
        t0 = (T.lo[x] - o) * inv; t1 = (T.hi[x] - o) * inv
        tn = np.maximum(np.minimum(t0, t1).max(1), 0.0); tf = np.minimum(t0, t1) * 0 + np.maximum(t0, t1); tf = tf.min(1)
        h = np.nonzero(T.used[x] & (tn <= tf) & (tn <= best))[0]
        for s in h[np.argsort(-tn[h], kind='stable')]:
            if T.type[x, s] == 0: st.append((float(tn[s]), 0, int(T.child[x, s]), 0))
            else: st.append((float(tn[s]), 1, x, int(s)))
    return nodes, blocks


def query(T, p):
    """zero length ray at p: every node whose slot box holds p."""
    nodes = []; st = [0]
    while st:
        x = st.pop(); nodes.append(x)
        h = np.nonzero(T.internal[x] & (T.lo[x] <= p).all(1) & (T.hi[x] >= p).all(1))[0]
        st.extend(int(T.child[x, s]) for s in h[::-1])
    return nodes


def rays_for(T, kind, count):
    rng = np.random.default_rng(7)
    lo = T.lo[0][T.used[0]].min(0); hi = T.hi[0][T.used[0]].max(0)
    if kind == 'camera':   # a 64 x 32 pixel patch in the middle of a 1024 x 996 pinhole image, grouped in 8 x 4 tiles (one tile = one warp)
        eye = np.array([0.0, 0.0, 3.5]); out = []
        for ty in range(8):
            for tx in range(8):
                for k in range(32):
                    px = 480 + 8 * tx + k % 8; py = 482 + 4 * ty + k // 8
                    d = np.array([(px + 0.5) / 1024 * 2 - 1, (py + 0.5) / 996 * 2 - 1, -2.5]); out.append((eye, d / np.linalg.norm(d)))
        return out[:count]
    out = []
    for _ in range(count):
        o = rng.uniform(lo, hi); d = rng.normal(size=3); out.append((o, d / np.linalg.norm(d)))
    return out


def new_offsets(T, bfs, pre, how):
    """byte offset of every node and a map for leaf blocks under a relayout. Child groups stay contiguous in slot order (the format requires it)."""
    n = T.n
    if how == 'real': return T.root + 128 * np.arange(n), None
    par = np.nonzero(T.nint)[0]
    if how == 'random':
        po = np.random.default_rng(3).permutation(par)
    else:
        rank = pre if how.startswith('dfs') else bfs
        po = par[np.argsort(rank[par])]
    off = np.zeros(n, np.int64); off[0] = T.root; pos = T.root + 128
    for p in po.tolist():
        c = T.child[p][T.child[p] >= 0]; off[c] = pos + 128 * np.arange(len(c)); pos += 128 * len(c)
    assert pos == T.root + 128 * n
    return off, po


def leaf_map(T, win, pre, how):
    """new byte offset of every leaf block when the leaf pool is rewritten in the node order of the relayout (the real pool order is kept for 'real')."""
    first, last = win; used = np.nonzero(T.leaf)
    if how == 'real': return None
    order = pre[used[0]] if how.startswith('dfs') else used[0]
    idx = np.lexsort((used[1], order)); f = first[used][idx]; l = last[used][idx]
    new = {}; pos = T.leafsec
    for a, b in zip(f.tolist(), l.tolist()):
        for o in range(a, b + 128, 128):
            if o not in new: new[o] = pos; pos += 128
    return new


def locality(T, name, bfs, pre, count):
    win = T.leaf_windows() if T.tri else None
    sets = collections.OrderedDict()
    if T.tri:
        cache = {}
        for kind in ('camera', 'random'):
            sets[kind] = [trace(T, win, o, d, cache) for o, d in rays_for(T, kind, count)]
    else:
        rng = np.random.default_rng(7)
        lo = T.lo[0][T.used[0]].min(0); hi = T.hi[0][T.used[0]].max(0)
        # queries at box centers of random leaf slots (the data's own distribution), sorted by Morton code so 32 consecutive ones are a coherent warp
        ln, ls = np.nonzero(T.leaf); pick = rng.choice(len(ln), count, replace=False); P = (T.lo[ln[pick], ls[pick]] + T.hi[ln[pick], ls[pick]]) / 2
        q = ((P - lo) / np.maximum(hi - lo, 1e-30) * 1023).astype(np.int64); key = np.zeros(len(P), np.int64)
        for b in range(10):
            for a in range(3): key |= ((q[:, a] >> b) & 1) << (3 * b + a)
        sets['coherent_queries'] = [(query(T, p), []) for p in P[np.argsort(key)]]
        sets['random_queries'] = [sets['coherent_queries'][i] for i in rng.permutation(count)]
    layouts = ['real', 'dfs', 'dfs_inline', 'bfs', 'random'] if T.tri else ['real', 'dfs', 'bfs', 'random']
    offs = {}
    for how in layouts:
        off, po = new_offsets(T, bfs, pre, 'dfs' if how == 'dfs_inline' else how)
        lm = leaf_map(T, win, pre, how) if T.tri and how in ('dfs',) else None
        if how == 'dfs_inline':   # each child group followed by the leaf blocks of the nodes in it, in DFS order: one pool
            first, last = win; off = np.zeros(T.n, np.int64); lm = {}; pos = T.root
            groups = [np.array([0])] + [T.child[p][T.child[p] >= 0] for p in po.tolist()]
            for grp in groups:
                off[grp] = pos + 128 * np.arange(len(grp)); pos += 128 * len(grp)
                for x in grp.tolist():
                    for k in np.nonzero(T.leaf[x])[0]:
                        for o in range(first[x, k], last[x, k] + 128, 128):
                            if o not in lm: lm[o] = pos; pos += 128
        offs[how] = (off, lm)
    res = {}
    base = T.base
    for kind, traces in sets.items():
        res[kind] = dict(nodes_per_ray=float(np.mean([len(t[0]) for t in traces])), blocks_per_ray=float(np.mean([len(t[1]) for t in traces])))
        for how in layouts:
            off, lm = offs[how]
            addr = []
            for nodes, blocks in traces:
                a = base + off[np.array(nodes)]
                if blocks: a = np.concatenate([a, base + np.array([lm[b] if lm else b for b in blocks], np.int64)])
                addr.append(a)
            r = dict(lines_per_ray=float(np.mean([len(np.unique(a >> 7)) for a in addr])))
            for sz in SIZES:
                r['per_ray_%d' % sz] = float(np.mean([len(np.unique(a // sz)) for a in addr]))
                r['per_warp_%d' % sz] = float(np.mean([len(np.unique(np.concatenate(addr[i:i + 32]) // sz)) for i in range(0, len(addr) - 31, 32)]))
            r['per_warp_lines'] = float(np.mean([len(np.unique(np.concatenate(addr[i:i + 32]) >> 7)) for i in range(0, len(addr) - 31, 32)]))
            # parent to child steps inside the same region (node fetches only)
            for sz in (4096, 65536):
                vis = [np.array(t[0]) for t in traces]
                r['child_in_parents_%d' % sz] = float(np.mean(np.concatenate([((base + off[v[1:]]) // sz) == ((base + off[T.parent[v[1:]]]) // sz) for v in vis if len(v) > 1])))
            res[kind][how] = r
    return res


def main():
    d, out = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or sorted(f[:-4] for f in os.listdir(d) if f.endswith('.gas'))
    assert not os.path.exists(out), 'refused: %s exists' % out
    R = {}
    for nm in names:
        T = Tree('%s/%s.gas' % (d, nm)); bfs, pre, level, levels = orders(T)
        R[nm] = dict(meta=T.meta, layout=layout_report(T, bfs, pre, level, levels), slots=slot_order(T), locality=locality(T, nm, bfs, pre, 2048 if T.tri else 4096))
        print(nm, 'done', flush=True)
    with open(out, 'x') as f: json.dump(R, f, indent=1)


if __name__ == '__main__':
    main()
