"""missing.py: for the short rays of F712 (share2) and the rays of `share`: records the edited graph walk A offers but the unit did not return, by owner node path, in A order. CPU only."""
import json, sys, os, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cmp_share as X
import numpy as np
def go(kind, run, gd, lanes):
    d = open(gd, 'rb').read(); T0, T, pa, pb = X.build(kind, d)
    P = json.load(open('%s/pred_%s.json' % (X.PRED, kind)))['rows']; L, st, fin = X.AN.lanes(run, gd)
    owner = {T.rec[k]: T.path[k[0]] for k in T.rec}
    for i in lanes:
        p = P[i]; o, dr = [-1.0, p['y'], p['z']], [1.0, 0, 0]
        A = T.walk(o, dr, 'A')[0]; obs = collections.Counter(r for r, c in L[i]['recs'])
        miss = [r for r in A if not obs[r]]; extra = [r for r in obs if r not in set(A)]
        print('lane', i, 'A', len(A), 'obs', sum(obs.values()), 'missing', len(miss), 'extra', len(extra), 'dups', sum(v - 1 for v in obs.values() if v > 1))
        if miss:
            pos = [A.index(r) for r in miss]; print('  first missing at A position', min(pos), 'last', max(pos), 'of', len(A), '; missing positions contiguous:', max(pos) - min(pos) + 1 == len(pos))
            c = collections.Counter(owner[r].rsplit('/', 1)[0] if owner[r] != '/' else '/' for r in miss)
            print('  by parent path (count):', dict(sorted(c.items())))
            tail = [r for k, r in enumerate(A) if k >= min(pos) and obs[r]]
            print('  records after the first missing position that the unit still returned:', len(tail), sorted(set(owner[r] for r in tail))[:12])
if __name__ == '__main__':
    go(sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]])
