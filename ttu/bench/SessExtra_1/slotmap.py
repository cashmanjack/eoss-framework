"""Decode the leaf slots of the saved GAS (private, /dev/shm) and test orders that map a leaf slot to its first record index (record table index of an answer)."""
import numpy as np, struct, json, glob, sys
T = '/dev/shm/sessx'
g = open(T + '/gas_1.bin', 'rb').read(); ro = struct.unpack_from('<I', g, 0xa0)[0]; root = struct.unpack_from('<Q', g, 0x20)[0]
def decode(o):
    org = struct.unpack_from('<3f', g, o + 4); rel = struct.unpack_from('<i', g, o + 0x1c)[0]; ex = g[o + 1:o + 4]
    kids = []; k = 0; slots = []
    for s in range(12):
        b = g[o + 0x20 + 8 * s: o + 0x28 + 8 * s]
        if b[4] == 0xff and b[5] == 0 and b[6] == 0 and b[7] == 0: continue
        u = [2.0 ** (ex[a] - 135) for a in range(3)]
        lo = [org[a] + b[2 * a] * u[a] for a in range(3)]; hi = [org[a] + (b[2 * a + 1] + 1) * u[a] for a in range(3)]
        if b[7] == 0: slots.append(('n', o + 128 * (rel + k), lo, hi, u)); k += 1
        else: slots.append(('l', b[7] & 0x3f, lo, hi, u))
    return slots
# BFS in decode order (as walk.cpp)
def order(bfs=True):
    leaves = []; q = [root]; i = 0
    while i < len(q) if bfs else q:
        o = q[i] if bfs else q.pop(); i += 1 if bfs else 0
        sl = decode(o); ch = []
        for s in sl:
            if s[0] == 'n': ch.append(s[1])
            else: leaves.append(s)
        (q.extend(ch) if bfs else q.extend(reversed(ch)))
    return leaves
if __name__ == '__main__':
    A = json.load(open(sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/sessx/w_all_*.json'))[-1]))
    allrec = set(o >> 3 for l in A['cand_rec_off'][:2000] for o in l)
    for name, bfs in (('BFS', True), ('DFS', False)):
        lv = order(bfs); cum = np.cumsum([0] + [l[1] for l in lv]); starts = set(cum[:-1].tolist())
        print(name, 'leaf slots', len(lv), 'records', cum[-1], 'answers whose record index is a slot start: %d of %d' % (len(allrec & starts), len(allrec)))
