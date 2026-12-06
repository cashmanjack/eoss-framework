"""Margin of every answered leaf slot: how far the query point lies outside the slot's decoded box (0 = inside). Uses slotmap's DFS order (every answer record index is a slot start)."""
import numpy as np, json, glob, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slotmap as S
T = S.T
lv = S.order(False); cum = np.cumsum([0] + [l[1] for l in lv]); start = {int(c): l for c, l in zip(cum[:-1], lv)}
A = json.load(open(sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/sessx/w_all_*.json'))[-1]))
Q = np.fromfile(T + '/pool.rays', '<f4').reshape(-1, 8)[:, :3]
cnt = np.load(T + '/cnt_1.npy')
rows = []
for i in range(40960):
    ans = [o >> 3 for o in A['cand_rec_off'][i]]
    for k, r in enumerate(ans):
        s = start[r]; lo = np.array(s[2]); hi = np.array(s[3]); u = np.array(s[4]); q = Q[i].astype(np.float64)
        m = np.maximum(lo - q, q - hi)      # per axis, > 0 outside
        rows.append((i, k, int(np.argmax(m)), float(m.max()), float((np.maximum(m, 0) / u).max()), s[1]))
R = np.array(rows)
out = R[:, 3] > 0
print('answered slots', len(R), 'of which the decoded slot box does not contain the point:', int(out.sum()), 'in', len(set(R[out, 0].astype(int))), 'rays')
print('outside by (units of the slot grid, max over axes): percentiles 0 25 50 75 100 =', np.percentile(R[out, 4], [0, 25, 50, 75, 100]))
print('outside by absolute amount: percentiles =', np.percentile(R[out, 3], [0, 25, 50, 75, 100]))
print('axis of the largest overshoot (0 x, 1 y, 2 z):', dict(zip(*np.unique(R[out, 2].astype(int), return_counts=True))))
print('prims in those slots:', dict(zip(*np.unique(R[out, 5].astype(int), return_counts=True))))
w = np.loadtxt(T + '/walk2_out.txt', skiprows=1, dtype=np.int64)
ncand = np.array([len(x) for x in A['cand_rec_off']])
ex = ncand - w[:, 1]
rays_out = np.zeros(40960, int); np.add.at(rays_out, R[out, 0].astype(int), 1)
print('per ray: answers outside the decoded box vs extra answers (answers - CPU slots):', dict(zip(*np.unique(np.stack([rays_out, ex]), axis=1, return_counts=True)[0:1])) if False else '')
import collections
print(collections.Counter(zip(rays_out.tolist(), ex.tolist())).most_common(12))
# side of the overshoot: below the box (q < lo, the ray would have to travel up to it) or above it (q > hi)
side = {}
for i, k, ax, m, mu, c in R[out]:
    i = int(i); r = A['cand_rec_off'][i][int(k)] >> 3; s = start[r]; q = Q[i].astype(np.float64); a = int(ax)
    side[(a, 'below' if q[a] < s[2][a] else 'above')] = side.get((a, 'below' if q[a] < s[2][a] else 'above'), 0) + 1
print('overshoot axis and side:', side)
# do other axes overshoot at the same time?  and: fraction of ALL answered slots whose point lies within one grid unit of a face of the decoded box (the exposure)
# S2: our answers expanded to their records (run length from the slot) against OptiX's intersection call log, per ray, in order
import struct
g = S.g; rt = np.frombuffer(g, dtype='<u4', offset=S.ro, count=2000000).reshape(-1, 2)[:, 0]
same = 0; setsame = 0; trunc = 0
for i in range(40960):
    ours = []
    for o in A['cand_rec_off'][i]:
        r = o >> 3; c = start[r][1]; ours += [int(rt[r + j]) for j in range(c)]
    ox = A['islog'][i]; n = ox[0]; lst = ox[1:1 + min(n, 64)]
    if n > 64: trunc += 1; ours = ours[:64]
    same += ours == lst; setsame += sorted(ours) == sorted(lst)
print('S2: rays with our expanded candidate sequence == OptiX call log in order: %d of 40960; as sets: %d; rays with more than 64 calls (log truncated): %d' % (same, setsame, trunc))
