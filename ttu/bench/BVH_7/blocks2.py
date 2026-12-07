"""Decode every block of a GAS with the rules found so far and check against the soup. usage: blocks2.py GAS TRIS [OUT.pkl]
Rules: footer word C (last 4 bytes): bits 0..14 = three 5 bit fields, stored low bit count per axis minus 1; bits 15..19 = id width minus 1; bits 20..23 = number of references minus 1; bits 24..28 = shared trailing zero count T (bit 29 always set); the stored fields are the bits above T.
Vertex stream from bit 0: vertex 0 whole (96 bits), then for every further vertex the low w bits of each axis (upper bits from vertex 0); unique primitives in first appearance order, 3 vertices each.
Ids: third footer word low 30 bits = id of reference 0; reference k (k >= 1) low (idwidth) bits at bit 944 - 14 (nt - 2) - idwidth k, upper bits from id 0."""
import sys, struct, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import blk
C = collections.Counter
def decode_block(b):
    Cw = struct.unpack_from('<I', b, 124)[0]; nt = ((Cw >> 20) & 15) + 1
    ids, w = blk.decode_ids(b, nt)
    uniq = []
    for i in ids:
        if i not in uniq: uniq.append(i)
    vs, ww, pos = blk.decode_stream(b, 3 * len(uniq) - 1)
    tris = {u: tuple(vs[3 * k:3 * k + 3]) for k, u in enumerate(uniq)}
    return nt, ids, uniq, tris, pos
if __name__ == '__main__':
    d = open(sys.argv[1], 'rb').read(); raw = open(sys.argv[2], 'rb').read(); T = struct.unpack('<%df' % (len(raw) // 4), raw)
    V = [struct.unpack('<3I', struct.pack('<3f', *T[3 * i:3 * i + 3])) for i in range(len(T) // 3)]
    leaf = struct.unpack_from('<Q', d, 0x10)[0]; stat = C(); bad = []
    for o in range(leaf, len(d), 128):
        b = d[o:o + 128]
        if not any(b): stat['zero block'] += 1; continue
        try: nt, ids, uniq, tris, pos = decode_block(b)
        except Exception: stat['undecodable (not a triangle block)'] += 1; continue
        ok = pos <= 896 and all(u < len(V) // 3 and tris[u] == tuple(V[3 * u:3 * u + 3]) for u in uniq)
        stat['ok' if ok else 'BAD'] += 1; stat['refs %d%s' % (nt, '' if len(uniq) == nt else ' (%d unique)' % len(uniq))] += 1
        if not ok: bad.append((o, nt, ids))
    print(dict(sorted(stat.items(), key=lambda x: str(x[0]))))
    for o, nt, ids in bad[:5]: print('BAD %x' % o, nt, ids)
