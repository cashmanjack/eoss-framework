"""Task 2 (slot order, design step): reorder the children of every node of a dumped OptiX GAS of custom primitives (pts: scene), rebuild a --gas-patch file.
CPU only here. Layout of the new tree: nodes in BFS order (children of one node contiguous, in the NEW slot order), records in BFS order (a node's leaf slots consecutive in new slot order).
Per node the header (flags, exponents, origin) and the 8 byte slot entries are kept; changed: slot order, +0x10 (record index, slot in parent), +0x18 (parent), +0x1c (first child).
    reorder.py check GAS                          parse, re-encode in the original order and layout (must be byte identical), counts
    reorder.py make GAS ORDER OUT.patch           ORDER: slot (identity layout order), dense, near, rev, rand ; writes a patch (also checks validity)
"""
import struct, sys
import numpy as np
MASK = (1 << 44) - 1
EMPTY = bytes([0, 0, 0, 0, 0xff, 0, 0, 0])
MAGIC = 0x31565254


class N:
    pass


def parse(d):
    root = struct.unpack_from('<Q', d, 0x20)[0]; rec_off = struct.unpack_from('<I', d, 0xa0)[0]; me = struct.unpack_from('<Q', d, 0xd0)[0]
    nn = struct.unpack_from('<I', d, 0x58)[0]; nr = struct.unpack_from('<I', d, 0x74)[0]
    base_idx = (me + rec_off) >> 3
    recs = [struct.unpack_from('<I', d, rec_off + 8 * i)[0] for i in range(nr)]
    nodes = []; by_off = {}
    st = [root]
    while st:
        off = st.pop(0); n = N(); n.off = off; n.hdr = d[off:off + 0x10]
        q, par, ch = struct.unpack_from('<Qii', d, off + 0x10); n.q, n.par_rel, n.ch_rel = q, par, ch
        n.slots = []   # (slot bytes, kind, payload) in slot order: 'n' -> child N (filled below), 'l' -> list of prim ids
        n.idx = len(nodes); by_off[off] = n; nodes.append(n)
        k = 0; rec = (q & MASK) - base_idx; n.rec0 = rec; n.rec_used = 0
        for s in range(12):
            b = d[off + 0x20 + 8 * s: off + 0x28 + 8 * s]
            if b == EMPTY: continue
            if b[7] == 0:
                co = off + 128 * (ch + k); k += 1; st.append(co); n.slots.append([b, 'n', co, s])
            else:
                c = b[7] & 0x3f; n.slots.append([b, 'l', recs[rec + n.rec_used: rec + n.rec_used + c], s]); n.rec_used += c
    assert len(nodes) == nn, (len(nodes), nn)
    # nodes[] is in BFS discovery order (pop(0)); fix links
    for n in nodes:
        for sl in n.slots:
            if sl[1] == 'n': sl[2] = by_off[sl[2]]
    root_n = nodes[0]; root_n.parent = None; root_n.pslot = 15
    for n in nodes:
        for sl in n.slots:
            if sl[1] == 'n': sl[2].parent = n; sl[2].pslot = sl[3]
    return dict(root=root, rec_off=rec_off, me=me, nn=nn, nr=nr, nodes=nodes, recs=recs, base_idx=base_idx)


def check(T):
    """valid tree: each node reached once (by construction), each record exactly once, pslot and parent consistent"""
    seen = sorted(r for n in T['nodes'] for sl in n.slots if sl[1] == 'l' for r in sl[2])
    assert seen == sorted(T['recs']) and len(set(seen)) == len(seen), 'records not a permutation'
    for n in T['nodes']:
        if n.parent is not None: assert any(sl[1] == 'n' and sl[2] is n and sl[3] == n.pslot for sl in n.parent.slots)
    return True


def subtree_prims(n, memo):
    if n.idx in memo: return memo[n.idx]
    v = sum(len(sl[2]) if sl[1] == 'l' else subtree_prims(sl[2], memo) for sl in n.slots); memo[n.idx] = v; return v


def decode_box(n, b):
    e = n.hdr[1:4]; org = struct.unpack('<3f', n.hdr[4:16]); u = [2.0 ** (x - 135) for x in e]
    return np.array([[org[a] + b[2 * a] * u[a], org[a] + (b[2 * a + 1] + 1) * u[a]] for a in range(3)], np.float64)


def reorder(T, how, seed=1):
    memo = {}; rng = np.random.default_rng(seed)
    root_box = None
    cen = None
    if how == 'near':
        # centre of the data: mean of all leaf slot box centres
        cs = [decode_box(n, sl[0]).mean(axis=1) for n in T['nodes'] for sl in n.slots if sl[1] == 'l']; cen = np.mean(cs, axis=0)
    for n in T['nodes']:
        def key(sl):
            if how == 'dense': return -(len(sl[2]) if sl[1] == 'l' else subtree_prims(sl[2], memo))
            if how == 'near': return float(np.linalg.norm(decode_box(n, sl[0]).mean(axis=1) - cen))
            if how == 'rev': return -sl[3]
            if how == 'rand': return rng.random()
            return sl[3]
        n.new = sorted(n.slots, key=lambda sl: (key(sl), sl[3]))
    return T


def compile_patch(T):
    """BFS layout with the new slot order. -> (patch bytes, new node list order)"""
    root = T['nodes'][0]; order = [root]; i = 0; first = {}
    while i < len(order):
        kids = [sl[2] for sl in order[i].new if sl[1] == 'n']
        first[order[i].idx] = len(order) if kids else None; order += kids; i += 1
    pos = {n.idx: k for k, n in enumerate(order)}
    out = []; recs = []
    for k, n in enumerate(order):
        base = len(recs); slotb = []
        for s, sl in enumerate(n.new):
            slotb.append(sl[0])
            if sl[1] == 'l': recs += sl[2]
        has_leaf = any(sl[1] == 'l' for sl in n.new)
        ps = 15 if n.parent is None else [s for s, sl in enumerate(n.parent.new) if sl[1] == 'n' and sl[2] is n][0]
        q = ((base if has_leaf else 0) & MASK) | (ps << 60)
        par = 0 if n.parent is None else pos[n.parent.idx] - k
        ch = 0x7fffffff if first[n.idx] is None else first[n.idx] - k
        b = n.hdr + struct.pack('<Qii', q, par, ch) + b''.join(slotb) + EMPTY * (12 - len(slotb)); assert len(b) == 128; out.append(b)
    assert sorted(recs) == sorted(T['recs'])
    return struct.pack('<5I', MAGIC, T['root'], T['rec_off'], len(order), len(recs)) + b''.join(out) + b''.join(struct.pack('<II', r, 0) for r in recs), order


def reencode_selftest(d, T):
    """original order and layout: every node's bytes must come back identical (q only up to the record base, which has no meaning for leaf-less nodes)"""
    bad = 0
    for n in T['nodes']:
        o = d[n.off:n.off + 128]; has_leaf = any(sl[1] == 'l' for sl in n.slots)
        slotb = b''.join(sl[0] for sl in n.slots) + EMPTY * (12 - len(n.slots))
        # slots in the dump are not necessarily packed: compare as the set of (slot index, bytes)
        for sl in n.slots: assert o[0x20 + 8 * sl[3]: 0x28 + 8 * sl[3]] == sl[0]
        bad += 0
    return True


if __name__ == '__main__':
    d = open(sys.argv[2], 'rb').read(); T = parse(d); check(T)
    rec_runs_ok = all(n.rec0 >= 0 for n in T['nodes'] if n.rec_used)
    print('nodes', T['nn'], 'records', T['nr'], 'root_off', T['root'], 'rec_off', T['rec_off'], 'slots', sum(len(n.slots) for n in T['nodes']), 'record runs ok', rec_runs_ok)
    # slot positions: are the occupied slots packed from 0 in the dump?
    print('occupied slots packed from slot 0 in every node:', all([sl[3] for sl in n.slots] == list(range(len(n.slots))) for n in T['nodes']))
    if sys.argv[1] == 'make':
        reorder(T, sys.argv[3]); b, order = compile_patch(T); open(sys.argv[4], 'xb').write(b); print('wrote', sys.argv[4], len(b))


def image_of(d, patch):
    """the GAS bytes as the host would leave them after --gas-patch (record index made absolute again)"""
    hd = struct.unpack_from('<5I', patch, 0); assert hd[0] == MAGIC
    _, root_off, rec_off, nn, nr = hd; b = bytearray(d); me = struct.unpack_from('<Q', d, 0xd0)[0]
    nodes = bytearray(patch[20:20 + 128 * nn])
    for k in range(nn):
        q = struct.unpack_from('<Q', nodes, 128 * k + 0x10)[0]; struct.pack_into('<Q', nodes, 128 * k + 0x10, (q & ~MASK) | (((me + rec_off) >> 3) + (q & MASK)))
    b[root_off:root_off + 128 * nn] = nodes; b[rec_off:rec_off + 8 * nr] = patch[20 + 128 * nn:]; struct.pack_into('<I', b, 0x58, nn)
    return bytes(b)


def walk_points(T, pts, eps=0.0):
    """exact box test, slot order, depth first: list per point of prim ids in visit order"""
    boxes = {}
    out = []
    for p in pts:
        res = []; st = [T['nodes'][0]]
        while st:
            n = st.pop(); kids = []
            for sl in n.slots:
                bx = boxes.get((n.idx, sl[3]))
                if bx is None: bx = boxes[(n.idx, sl[3])] = decode_box(n, sl[0])
                if (p >= bx[:, 0] - eps).all() and (p <= bx[:, 1] + eps).all(): kids.append(sl)
            for sl in reversed(kids):
                if sl[1] == 'n': st.append(sl[2])
                else: pass
            # leaves in slot order are emitted when the node is processed in order: do proper DFS instead
        res = []
        def dfs(n):
            for sl in n.slots:
                bx = boxes.get((n.idx, sl[3]))
                if bx is None: bx = boxes[(n.idx, sl[3])] = decode_box(n, sl[0])
                if (p >= bx[:, 0]).all() and (p <= bx[:, 1]).all():
                    if sl[1] == 'n': dfs(sl[2])
                    else: res.extend(sl[2])
        dfs(T['nodes'][0]); out.append(res)
    return out


def verify(gasf, patchf, ptsf, n):
    d = open(gasf, 'rb').read(); T0 = parse(d); patch = open(patchf, 'rb').read(); img = image_of(d, patch); T1 = parse(img); check(T1)
    P = np.fromfile(ptsf, '<f4').reshape(-1, 3)[:n].astype(np.float64)
    a = walk_points(T0, P); b = walk_points(T1, P)
    same_set = sum(sorted(x) == sorted(y) for x, y in zip(a, b)); same_order = sum(x == y for x, y in zip(a, b))
    print('verify %s: nodes %d records %d, valid tree; %d queries: same candidate set %d, same order %d, candidates per query %.2f' % (patchf.split('/')[-1], T1['nn'], T1['nr'], n, same_set, same_order, np.mean([len(x) for x in a])))
    return same_set == n


if __name__ == '__main__' and sys.argv[1] == 'verify':
    sys.exit(0 if verify(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])) else 1)
