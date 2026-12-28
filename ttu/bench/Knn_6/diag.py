"""CPU diagnosis of F750's failed queries (3b item 3): which queries fail, how many points lie inside the box at each round radius, the 16th neighbour distance. /usr/bin/python3 diag.py NAME"""
import glob, sys, numpy as np
from scipy.spatial import cKDTree
n = sys.argv[1]; T = '/dev/shm/knn4'; R = '/local/scratch/a/cashman3/raw/knn4'
import json
info = json.load(open('%s/info_%s.json' % (T, n))); r0 = info['r0']
P = np.loadtxt('%s/pts_%s.csv' % (T, n), delimiter=',', dtype=np.float32); Pd = P.astype(np.float64)
import os; fs = [f for f in glob.glob('%s/lists_ours_%s_2*.bin' % (R, n)) if os.path.getsize(f) == len(P) * 128]; a = np.fromfile(sorted(fs)[-1], np.uint32).reshape(-1, 32)
ids, d = a[:, :16], a[:, 16:].copy().view(np.float32)
tree = cKDTree(Pd); td, ti = tree.query(Pd, k=16, workers=-1); td2 = np.sort(td ** 2, 1)
ok = (ids < len(P)).all(1) & (np.abs(np.sort(d.astype(np.float64), 1) - td2) <= 1e-5 * td2 + 1e-15).all(1)
bad = np.where(~ok)[0]; print(n, 'failed', len(bad), 'of', len(P), 'r0', r0)
if len(bad) > 200000: bad = np.random.default_rng(1).choice(bad, 3000, replace=False); print('sampled 3000 of them')
d16 = td[bad, 15]
print('16th neighbour distance of failed queries / r0: percentiles 10 50 90 99:', np.percentile(d16 / r0, [10, 50, 90, 99]).round(2), '| of all queries:', np.percentile(td[:, 15] / r0, [10, 50, 90, 99]).round(2))
need = np.ceil(np.log2(np.maximum(d16 / r0, 1))).astype(int)   # doubling rounds needed: round k has radius r0 * 2^k
print('rounds needed (1 + ceil log2 (d16 / r0)): percentiles 50 90 99 max', np.percentile(need + 1, [50, 90, 99, 100]).round(1), '| all queries max', int((np.ceil(np.log2(np.maximum(td[:, 15] / r0, 1))) + 1).max()), '| share of all queries needing > 15 rounds', float((np.ceil(np.log2(np.maximum(td[:, 15] / r0, 1))) + 1 > 15).mean()))
# points inside the box (Chebyshev radius) of the radius where the 16th neighbour first fits
k = np.minimum(need, 14); rad = r0 * 2.0 ** k
cnt = np.array([len(tree.query_ball_point(Pd[q], x * 1.0, p=np.inf)) for q, x in zip(bad[:3000], rad[:3000])])
print('points inside the box at the round the stop rule needs: percentiles 50 90 99 max', np.percentile(cnt, [50, 90, 99, 100]).round(0), '| share above 1000:', float((cnt > 1000).mean()), 'above 64:', float((cnt > 64).mean()))
dup = np.array([len(tree.query_ball_point(Pd[q], 0.0, p=np.inf)) for q in bad[:3000]])
print('exact duplicates of the query point (incl. itself): percentiles 50 90 99 max', np.percentile(dup, [50, 90, 99, 100]), '| share with >= 16:', float((dup >= 16).mean()), '>= 64:', float((dup >= 64).mean()))
