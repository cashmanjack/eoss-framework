"""Tile_1 evaluation: candidates per query, node visits, tree bytes and depth for (a) the real OptiX tree of cubes (cwalk output) and (b) one node per point with k disjoint boxes covering the radius sphere.
usage: evaltile.py NAME(uni|por) DATADIR TILEDIR WALKDIR OUT.json"""
import glob, json, math, os, sys
import numpy as np
from scipy.spatial import cKDTree
name, D, TD, WD, outp = sys.argv[1:6]
info = json.load(open(D + '/info.json'))['uniform' if name == 'uni' else 'porto']; r = info['r']; nq = info['q']
P = np.fromfile('%s/%s_pts.f32' % (D, name), np.float32).reshape(-1, 3).astype(np.float64); Q = P[:nq]; N = len(P); res = dict(name=name, n=N, r=r, queries=nq)
tree = cKDTree(P)
nb = tree.query_ball_point(Q, r * (1 + 1e-9), return_length=True); res['neighbors_per_query'] = float(nb.mean())
cube = tree.query_ball_point(Q, r * (1 + 1e-9), p=np.inf, return_length=True); res['exact_cube_hits_per_query'] = float(cube.mean())
# (a) real OptiX tree
w = np.fromfile(WD + '/%s_walk.i32' % name, np.int32).reshape(-1, 2); res['a_candidates_per_query'] = float(w[:, 0].mean()); res['a_nodes_visited_per_query'] = float(w[:, 1].mean())
# (b)
u = 2.0 ** math.ceil(math.log2(2 * r / 256)); res['grid_step'] = u; res['cells_across_cube'] = 2 * r / u; assert abs(r / u - round(r / u)) > 1e-3
ncell = math.ceil(2 * r / u)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tiling
def snapped_tiles(js):
    shape, fr = js['shape'], js['cuts']; cells = [[(-1.0, 1.0)] * 3]
    for (li, ax), f in zip(shape, fr):
        c = cells[li]; lo, hi = c[ax]; x = lo + f * (hi - lo); xs = round((x + 1) * r / u) * u / r - 1   # snap the cut to a grid line
        xs = min(max(xs, lo + 1e-12), hi - 1e-12)
        a = list(c); b = list(c); a[ax] = (lo, xs); b[ax] = (xs, hi); cells[li] = a; cells.append(b)
    tiles = [tiling.bbox(c) for c in cells]; return [t for t in tiles if t]
rr = r + u   # search radius (tiles round outward by less than one grid step)
CH = 2048
for k in (6, 9, 12):
    js = min((json.load(open(f)) for f in glob.glob('%s/k%d*.json' % (TD, k))), key=lambda j: j['volume'])
    T = snapped_tiles(js); lo = np.zeros((len(T), 3)); hi = np.zeros((len(T), 3))
    for i, t in enumerate(T):
        for a in range(3): lo[i, a] = math.floor((t[a][0] + 1) * r / u + 1e-9); hi[i, a] = math.ceil((t[a][1] + 1) * r / u - 1e-9)   # decoded box [lo, hi] in grid steps (hi = hi index + 1)
    cand = 0; slots = 0; miss = 0; nbmask = 0
    for qi in range(nq):
        if qi % CH == 0: chunk = tree.query_ball_point(Q[qi:qi + CH], rr, p=np.inf)
        ids = chunk[qi % CH]
        if not ids: continue
        d = (Q[qi] - (P[ids] - r)) / u          # cell coordinates of the query in each candidate point's node grid
        inside = ((d[:, None, :] >= lo[None]) & (d[:, None, :] <= hi[None])).all(2)   # points x tiles
        hit = inside.any(1); cand += int(hit.sum()); slots += int(inside.sum())
        dd = np.linalg.norm(P[ids] - Q[qi], axis=1); miss += int(((dd <= r * (1 + 1e-9)) & ~hit).sum())
    vol = sum(float(np.prod(hi[i] - lo[i])) for i in range(len(T))) / (2 * r / u) ** 3
    res['b%d' % k] = dict(tiles=len(T), covering_volume_vs_cube=vol, continuous_volume_vs_cube=js['ratio_cube'], candidates_per_query=cand / nq, tile_entries_per_query=slots / nq, true_neighbors_missed=miss)
# upper tree (12 wide, Morton order) and bytes / depth / visits
def morton(P):
    lo = P.min(0); s = (P.max(0) - lo).max() or 1.0; X = np.minimum(((P - lo) / s * 1023).astype(np.uint64), 1023); m = np.zeros(len(P), np.uint64)
    for b in range(10):
        for a in range(3): m |= ((X[:, a] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + a)
    return m
order = np.argsort(morton(P), kind='stable'); lo = (P[order] - r); hi = (P[order] + r); levels = []; visits = 0.0
while len(lo) > 1:
    g = (len(lo) + 11) // 12; idx = np.arange(len(lo)) // 12
    nlo = np.full((g, 3), np.inf); nhi = np.full((g, 3), -np.inf); np.minimum.at(nlo, idx, lo); np.maximum.at(nhi, idx, hi); lo, hi = nlo, nhi; levels.append((lo.copy(), hi.copy()))
upper = sum(len(l[0]) for l in levels); res['b_upper_nodes'] = upper; res['b_upper_levels'] = len(levels); res['b_depth_nodes_on_path'] = len(levels) + 1
for lo_, hi_ in levels:
    c = (lo_ + hi_) / 2; half = ((hi_ - lo_) / 2).max(); t = cKDTree(c)
    v = 0
    for qi in range(nq):
        if qi % CH == 0: cand = t.query_ball_point(Q[qi:qi + CH], half, p=np.inf)
        ids = cand[qi % CH]
        if ids: v += int(((Q[qi] >= lo_[ids]) & (Q[qi] <= hi_[ids])).all(1).sum())
    visits += v / nq
res['b_upper_nodes_visited_per_query'] = visits; res['b_point_nodes_visited_per_query'] = res['exact_cube_hits_per_query']
res['b_bytes'] = 128 * (N + upper) + 128 * N; res['b_bytes_per_point'] = res['b_bytes'] / N
res['a_bytes'] = os.path.getsize(WD + '/%s.gas' % name); res['a_bytes_per_point'] = res['a_bytes'] / N
json.dump(res, open(outp, 'x'), indent=1); print(json.dumps(res, indent=1))
