"""Check David's spec on one GAS dump + its tris file. usage: fields.py GAS TRIS   (node walk, per node field tables)
Prints counts only (no node bytes)."""
import struct, sys, collections
d = open(sys.argv[1], 'rb').read()
T = struct.unpack('<%df' % (len(open(sys.argv[2], 'rb').read()) // 4), open(sys.argv[2], 'rb').read())
ntri = len(T) // 9
u32 = lambda o: struct.unpack_from('<I', d, o)[0]; i32 = lambda o: struct.unpack_from('<i', d, o)[0]
root = struct.unpack_from('<Q', d, 0x20)[0]; nn = u32(0x58); leafsec = struct.unpack_from('<Q', d, 0x10)[0]
def slots(n):
    out = []
    for s in range(12):
        b = d[n + 0x20 + 8 * s: n + 0x28 + 8 * s]
        if b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0: continue
        out.append((s, b))
    return out
nodes = {}; st = [(root, None, None)]; order = []
while st:
    n, par, ps = st.pop(); info = dict(par=par, slot=ps, ch=[], leaf=[]); nodes[n] = info; order.append(n)
    rel = i32(n + 0x1c); k = 0
    for s, b in slots(n):
        if b[7] == 0: info['ch'].append((s, n + 128 * (rel + k))); k += 1
        else: info['leaf'].append((s, b))
    for s, c in info['ch']: st.append((c, n, s))
print('nodes', len(nodes), 'hdr', nn, 'ntri', ntri, 'size', len(d), 'root', hex(root), 'leafsec', hex(leafsec))
C = collections.Counter
# A4 parent pointer, A6 slot bits
bad_par = C(); par_vals = C(); w14 = {}
for n, i in nodes.items():
    p = i32(n + 0x18); w = u32(n + 0x14); w14[n] = w
    if i['par'] is None: par_vals['root:%#x' % (p & 0xffffffff)] += 1; continue
    bad_par['rel_bytes_ok' if n + p == i['par'] else ('rel_128_ok' if n + 128 * p == i['par'] else 'bad')] += 1
print('A4 parent ptr:', dict(bad_par), dict(par_vals))
print('A6 +0x14 bits 28..31 == slot in parent:', C((w14[n] >> 28) == i['slot'] for n, i in nodes.items() if i['par'] is not None))
print('A6 +0x14 bits 24..27 values:', dict(sorted(C((w14[n] >> 24) & 15 for n in nodes).items())))
print('A6 +0x14 bits 0..23: distinct', len({w14[n] & 0xffffff for n in nodes}), 'sample', sorted(C(w14[n] & 0xffffff for n in nodes).items())[:6])
print('A0 type byte:', dict(C(d[n] for n in nodes)))
print('A0 exps:', dict(C(tuple(d[n + 1:n + 4]) for n in nodes).most_common(5)))
print('children per node', dict(sorted(C(len(i['ch']) for i in nodes.values()).items())), 'leaf slots per node', dict(sorted(C(len(i['leaf']) for i in nodes.values()).items())))
print('byte6 values', dict(C(b[6] for i in nodes.values() for s, b in i['leaf'])), 'internal byte6', dict(C(d[n + 0x26 + 8 * s] for n, i in nodes.items() for s, c in i['ch'])))
print('leaf byte7', dict(sorted(C(b[7] for i in nodes.values() for s, b in i['leaf']).items())))
print('+0x10 word of nodes: sample', [i32(n + 0x10) for n in list(nodes)[:8]])
