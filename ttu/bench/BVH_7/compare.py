"""Plain vs compacted GAS of one scene, node by node by slot path: node header, slot records, and the primitive ids of every slot. usage: compare.py A.gas B.gas  (counts only)"""
import sys, struct, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import blocks2
C = collections.Counter
def load(p):
    d = open(p, 'rb').read(); root = struct.unpack_from('<Q', d, 0x20)[0]; leaf = struct.unpack_from('<Q', d, 0x10)[0]; out = {}
    st = [(root, ())]
    while st:
        n, path = st.pop(); rel = struct.unpack_from('<i', d, n + 0x1c)[0]; k = 0; slots = []; cb = n + struct.unpack_from('<i', d, n + 0x10)[0]; ct = (struct.unpack_from('<I', d, n + 0x14)[0] >> 24) & 15
        for s in range(12):
            b = d[n + 0x20 + 8 * s: n + 0x28 + 8 * s]
            if b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0: continue
            if b[7] == 0: st.append((n + 128 * (rel + k), path + (s,))); k += 1; slots.append((s, bytes(b), None)); continue
            eb = cb + 128 * (b[7] & 7); et = (b[7] >> 3) & 15
            if et == 15: eb += 128; et = 0
            ids = []; o, t = cb, ct
            while (o, t) != (eb, et) and o <= eb:
                try: nt, bid, uniq, tris, pos = blocks2.decode_block(d[o:o + 128])
                except Exception: ids = None; break
                if t >= nt: o += 128; t = 0; continue
                ids.append(bid[t]); t += 1
            slots.append((s, bytes(b), tuple(ids) if ids is not None else None)); cb, ct = eb, et
        out[path] = (bytes(d[n:n + 0x10]), struct.unpack_from('<I', d, n + 0x14)[0], tuple(slots))
    return out
a = load(sys.argv[1]); b = load(sys.argv[2]); st = C()
st['nodes A / B'] = '%d / %d' % (len(a), len(b)); st['same path set'] = set(a) == set(b)
for p in a:
    if p not in b: continue
    x, y = a[p], b[p]
    st['header 0x00..0x0f equal' if x[0] == y[0] else 'header differs'] += 1
    st['+0x14 equal' if x[1] == y[1] else '+0x14 differs'] += 1
    st['slot bytes equal' if [s[:2] for s in x[2]] == [s[:2] for s in y[2]] else 'slot bytes differ'] += 1
    st['slot ids equal' if [s[2] for s in x[2]] == [s[2] for s in y[2]] else 'slot ids differ'] += 1
print(dict(st))
