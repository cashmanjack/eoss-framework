"""decode_dag.py KIND RUNJSON GASDUMP: for every session of every lane, the rest of the traversal read from the session's own words:
   rest = leaf items of the list + each node entry (node, cursor) expanded (children after the cursor, distance order, EDITED pointers) + climb from the LAST node entry through the STORED parent (+0x18) and stored slot (F524).
Compared (multiset of leaf slot start records) with what the unit really returned in the later sessions.  CPU only; private output (counts)."""
import json, struct, sys, os, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cmp_share as X, climb as CL
FLAG = os.environ.get('CLIMB', 'stored')

def full(U, n, cur, o, d, depth=0):
    """all leaf slot records below node n after cursor (16 = all), distance order, edited pointers"""
    out = []; ents = U.hits(n, o, d) if cur == 16 else U.after(n, cur, o, d) and None
    if cur != 16:
        ents = None
    es = [x for _, _, x in U.hits(n, o, d)] if cur == 16 else U.after(n, cur, o, d)
    for e in es:
        out += [e[1]] if e[0] == 'L' else full(U, e[1], 16, o, d, depth + 1)
    return out

def decode(U, T, words, g32, gas, ro, o, d):
    items, nodes, base = [], [], None
    for lo, hi in words:
        if not (lo or hi): continue
        if hi & 0x10000000: base = ((((lo << 3) - gas - ro) & 0xffffffff)) // 8
        elif hi >> 16 == 0x0050:
            off = hi & 0x7ff; off -= 0x800 if off & 0x400 else 0; items.append(base + off)
        elif (hi >> 16) & 0xff == 0x48:
            nd = ((lo << 7) - g32) & 0xffffffff; nodes.append((nd, (hi >> 10) & 63))
        else: raise ValueError
    rest = list(items)
    for nd, cur in nodes: rest += full(U, nd, cur, o, d)
    if nodes and FLAG != 'none':
        x = nodes[-1][0]
        while T.par[x] is not None:
            p = T.par[x]; s = U.slot[x]
            for e in U.after(p, s, o, d): rest += [e[1]] if e[0] == 'L' else full(U, e[1], 16, o, d)
            x = p
    return rest

def main():
    kind, run, gd = sys.argv[1:4]
    d0 = open(gd, 'rb').read(); T0, T, pa, pb = X.build(kind, d0); U = CL.Unit(T)
    j = json.load(open(run)); gas = int(j['gas'], 16); g32 = gas & 0xffffffff; ro = struct.unpack_from('<I', d0, 0xa0)[0]; stride = j['cand_stride']
    P = json.load(open('%s/pred_%s.json' % (X.PRED, kind)))['rows']; res = {}
    for i, lane in enumerate(j['cands'][0]['lanes']):
        if i >= len(P): break
        o = np.array([-1.0, P[i]['y'], P[i]['z']]); d = np.array([1.0, 0, 0]); S = []
        for k in range(0, len(lane), stride):
            a = lane[k:k + stride]
            cand = (((a[4] << 32) | a[3]) * 8 - gas - ro) // 8 if a[0] else None
            S.append((cand, [(a[q], a[q + 1]) for q in (5, 7, 9, 11)]))
        ok = bad = 0; firstbad = None; okv = []
        for s in range(len(S)):
            fut = sorted(c for c, w in S[s + 1:] if c is not None)
            try: pred = sorted(decode(U, T, S[s][1], g32, gas, ro, o, d))
            except Exception as e: pred = None
            okv.append(pred == fut)
            if pred == fut: ok += 1
            else:
                bad += 1; firstbad = s if firstbad is None else firstbad
        suf = len(S)
        while suf > 0 and okv[suf - 1]: suf -= 1
        res[i] = (P[i]['cat'], len(S), ok, bad, 'suffix_ok_from %d, last bad %d' % (suf, suf - 1))
    for i, r in res.items(): print('lane %2d %-11s sessions %3d decode ok %3d bad %3d first bad %s' % ((i,) + r))
    tot = collections.Counter()
    for r in res.values(): tot[(r[0], r[3] == 0)] += 1
    print(dict(tot))
if __name__ == '__main__': main()
