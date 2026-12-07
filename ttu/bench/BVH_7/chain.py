"""Leaf cursor chain over all nodes: start = (node + w10, w14 bits 24..27); each leaf slot moves it by (blocks advanced, end triangle). usage: chain.py GAS"""
import sys, struct, collections
C = collections.Counter
d = open(sys.argv[1], 'rb').read(); root = struct.unpack_from('<Q', d, 0x20)[0]; nn = struct.unpack_from('<I', d, 0x58)[0]; leaf = struct.unpack_from('<Q', d, 0x10)[0]
nodes = []; st = C()
for n in range(root, root + 128 * nn, 128):
    w10 = struct.unpack_from('<i', d, n + 0x10)[0]; w14 = struct.unpack_from('<I', d, n + 0x14)[0]
    sl = [d[n + 0x27 + 8 * s] for s in range(12) if d[n + 0x27 + 8 * s] and not (d[n + 0x24 + 8 * s] == 0xff and d[n + 0x25 + 8 * s] == 0 and d[n + 0x26 + 8 * s] == 0)]
    if not sl:
        st['no leaf slots: w10 == 0' if w10 == 0 else 'no leaf slots: w10 != 0'] += 1; st['no leaf slots: w14 low 28 bits zero' if (w14 & 0x0fffffff) == 0 else 'no leaf slots: w14 low 28 nonzero'] += 1; continue
    cb = n + w10; ct = (w14 >> 24) & 15
    if w10 % 128 or not (leaf <= cb < len(d)): st['start not aligned or outside leaf section'] += 1; continue
    ob, ot = cb, ct
    for b in sl: cb += 128 * (b & 7); ct = (b >> 3) & 15
    nodes.append((ob, ot, cb, ct, n))
nodes.sort()
st['nodes with leaf slots'] = len(nodes)
for (a, at, e, et, n), (b, bt, e2, et2, n2) in zip(nodes, nodes[1:]):
    st['next node starts at end of previous' if (b, bt) == (e, et) else ('next node starts at same start (shared run)' if (b, bt) == (a, at) else 'other')] += 1
print(sys.argv[1].split('/')[-1], dict(sorted(st.items())))
