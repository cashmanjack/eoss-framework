"""anchor.py KIND RUN GAS: per lane, the first session whose LAST node entry lies in the shared block (a node whose stored parent is not the node that holds its pointer) and whether the lane returned fewer records than the edited graph's list (A). CPU only."""
import json, struct, sys, os, collections
import numpy as np
import cmp_share as X, climb as CL
kind, run, gd = sys.argv[1:4]
d0 = open(gd, 'rb').read(); T0, T, pa, pb = X.build(kind, d0); U = CL.Unit(T)
j = json.load(open(run)); gas = int(j['gas'], 16); g32 = gas & 0xffffffff; ro = struct.unpack_from('<I', d0, 0xa0)[0]; st = j['cand_stride']
P = json.load(open('%s/pred_%s.json' % (X.PRED, kind)))['rows']
shared = set(T.first_children(d0, T.off[pb]))
L, _, _ = X.AN.lanes(run, gd)
for i, lane in enumerate(j['cands'][0]['lanes'][:len(P)]):
    o, dr = [-1.0, P[i]['y'], P[i]['z']], [1.0, 0, 0]; A = len(T.walk(o, dr, 'A')[0]); obs = len(L[i]['recs'])
    first = None; anyshared = 0
    for k in range(0, len(lane), st):
        a = lane[k:k + st]; nodes = []
        for q in (5, 7, 9, 11):
            lo, hi = a[q], a[q + 1]
            if (hi >> 16) & 0xff == 0x48 and not (hi & 0x10000000): nodes.append(((lo << 7) - g32) & 0xffffffff)
        if nodes and nodes[-1] in shared:
            anyshared += 1
            if first is None: first = k // st
    if P[i]['cat'] == 'both' or first is not None:
        print('lane %2d %-11s A %3d obs %3d %s | first session with last node entry in the shared block: %s (%d sessions)' % (i, P[i]['cat'], A, obs, 'SHORT' if obs < A else ('+%d' % (obs - A) if obs > A else 'equal'), first, anyshared))
