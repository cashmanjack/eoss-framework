import json, struct, sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'Dag_2'))
import model as M, edit as E
PRED = os.path.expanduser('~/eoss/notes/dag2/pred')
def main(argv):
    kind, run, gd = argv[1:4]; lanes = [int(x) for x in argv[4:]]
    d = open(gd, 'rb').read(); T = M.Tree(d); j = json.load(open(run)); gas = int(j['gas'], 16); g32 = gas & 0xffffffff; ro = struct.unpack_from('<I', d, 0xa0)[0]
    P = json.load(open('%s/pred_%s.json' % (PRED, kind)))['rows']; stride = j['cand_stride']
    owner = {}
    for o in T.W:
        for s, pr, B in T.leaf[o]: owner[T.rec[(o, s)]] = (T.path[o], s)
    A = {i: None for i in lanes}
    for i in lanes:
        p = P[i]; o, dr = [-1.0, p['y'], p['z']], [1.0, 0, 0]
        print('=== lane', i, p['cat'], 'ray y %.4f z %.4f' % (p['y'], p['z']))
        w = j['cands'][0]['lanes'][i]; first = None
        for k in range(0, len(w), stride):
            a = w[k:k + stride]; s = k // stride
            if a[0]:
                r = (((a[4] << 32) | a[3]) * 8 - gas - ro) // 8; cand = '%s s%d x%d' % (owner.get(r, ('?', 0))[0], owner.get(r, ('?', 0))[1], a[2] & 63)
            else: cand = '-'
            ents = []
            for q in (5, 7, 9, 11):
                lo, hi = a[q], a[q + 1]
                if not (lo or hi): continue
                if hi & 0x10000000: ents.append('H')
                elif hi >> 16 == 0x0050: ents.append('i%d' % ((hi >> 11) & 15))
                elif (hi >> 16) & 0xff == 0x48:
                    off = ((lo << 7) - g32) & 0xffffffff; nd = T.path.get(off); cur = (hi >> 10) & 63
                    ents.append('N %s c%s' % (nd if nd is not None else 'off%x' % off, '-' if cur == 16 else cur))
                else: ents.append('?%08x' % hi)
            f = a[5 + 1] if False else a[6]; flag = (a[6] >> 31) & 1 if (a[5] or a[6]) else 0; cnt = (a[6] >> 25) & 3
            print('%3d %-22s | f%d n%d | %s' % (s, cand, flag, cnt, ' ; '.join(ents)))
