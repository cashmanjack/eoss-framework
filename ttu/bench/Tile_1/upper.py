"""Tile_1: upper tree of the one node per point design with a better order than Morton: points ordered by a k-d tree (median split on the widest axis down to groups of 12), then 12 wide levels over consecutive nodes.
usage: upper.py NAME DATADIR OUT.json   (nodes visited per query by level, total upper nodes, levels)"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
name, D, outp = sys.argv[1:4]; info = json.load(open(D + '/info.json'))['uniform' if name == 'uni' else 'porto']; r = info['r']; nq = info['q']
P = np.fromfile('%s/%s_pts.f32' % (D, name), np.float32).reshape(-1, 3).astype(np.float64); Q = P[:nq]; N = len(P)
def kdorder(P):
    idx = np.arange(len(P)); out = []; st = [idx]
    while st:
        a = st.pop()
        if len(a) <= 12: out.append(a); continue
        X = P[a]; ax = int(np.argmax(X.max(0) - X.min(0))); o = np.argsort(X[:, ax], kind='stable'); a = a[o]; h = len(a) // 2
        st.append(a[h:]); st.append(a[:h])
    return np.concatenate(out)
order = kdorder(P); lo = P[order] - r; hi = P[order] + r; levels = []
while len(lo) > 1:
    g = (len(lo) + 11) // 12; idx = np.arange(len(lo)) // 12
    nlo = np.full((g, 3), np.inf); nhi = np.full((g, 3), -np.inf); np.minimum.at(nlo, idx, lo); np.maximum.at(nhi, idx, hi); lo, hi = nlo, nhi; levels.append((lo.copy(), hi.copy()))
res = dict(name=name, order='kd median split, groups of 12', upper_nodes=sum(len(l[0]) for l in levels), levels=len(levels), per_level_nodes=[len(l[0]) for l in levels]); vis = []; CH = 2048
for lo_, hi_ in levels:
    c = (lo_ + hi_) / 2; half = ((hi_ - lo_) / 2).max(); t = cKDTree(c); v = 0
    for qi in range(nq):
        if qi % CH == 0: cand = t.query_ball_point(Q[qi:qi + CH], half, p=np.inf)
        ids = cand[qi % CH]
        if ids: v += int(((Q[qi] >= lo_[ids]) & (Q[qi] <= hi_[ids])).all(1).sum())
    vis.append(v / nq)
res['upper_nodes_visited_per_level'] = vis; res['upper_nodes_visited_per_query'] = sum(vis)
json.dump(res, open(outp, 'x'), indent=1); print(json.dumps(res))
