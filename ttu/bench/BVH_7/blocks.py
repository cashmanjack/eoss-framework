"""Decode every 128 byte block of a GAS leaf section and match it to the soup. usage: blocks.py GAS TRIS  (counts only)"""
import sys, struct, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import blk
C = collections.Counter
d = open(sys.argv[1], 'rb').read(); raw = open(sys.argv[2], 'rb').read(); T = struct.unpack('<%df' % (len(raw) // 4), raw)
V = [struct.unpack('<3I', struct.pack('<3f', *T[3 * i:3 * i + 3])) for i in range(len(T) // 3)]
tri = {}
for k in range(len(V) // 3): tri.setdefault(tuple(V[3 * k:3 * k + 3]), []).append(k)
leaf = struct.unpack_from('<Q', d, 0x10)[0]; res = []; stat = C()
for o in range(leaf, len(d), 128):
    b = d[o:o + 128]
    if not any(b): stat['zero block'] += 1; continue
    Cw = struct.unpack_from('<I', b, 124)[0]; nt = ((Cw >> 20) & 15) + 1
    vs, w, pos = blk.decode_stream(b, 3 * nt - 1)
    prims = []
    for k in range(nt):
        g = tuple(vs[3 * k:3 * k + 3]); p = tri.get(g)
        prims.append(p[0] if p else None)
    ok = all(p is not None for p in prims); stat['ok' if ok else 'nomatch'] += 1; stat['nt%d' % nt] += 1
    res.append((o, nt, prims, struct.unpack_from('<4I', b, 112), pos, ok))
print(dict(stat))
bad = [r for r in res if not r[5]][:5]
for r in bad: print('BAD %x' % r[0], r[1], r[2], ['%08x' % x for x in r[3]], r[4])
for r in res[:12]: print('%x' % r[0], r[1], r[2], ['%08x' % x for x in r[3]], r[4])
import pickle; pickle.dump(res, open(sys.argv[3], 'wb')) if len(sys.argv) > 3 else None
