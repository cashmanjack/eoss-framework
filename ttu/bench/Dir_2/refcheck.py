# Brute force check of run.py's cKDTree reference on 200 queries per cell.
import numpy as np
from scipy.spatial import cKDTree
for name, path in (('uni1m', '/dev/shm/priorfix/uni1m.csv'), ('porto1m', '/dev/shm/boxcost/porto1m.csv')):
    P = np.loadtxt(path, delimiter=',').astype(np.float32).astype(np.float64); T = cKDTree(P); rng = np.random.default_rng(1)
    for k in (5, 50):
        bad = 0
        for q in rng.integers(0, len(P), 200):
            d = np.sqrt(((P - P[q]) ** 2).sum(1)); d[q] = np.inf; b = np.sort(np.partition(d, k)[:k])
            dd, ii = T.query(P[q], k + 1); keep = ii != q; t = dd[keep][:k] if (~keep).any() else dd[:k]
            bad += not np.allclose(b, t, rtol=1e-12, atol=0)
        print(name, k, 'reference mismatches', bad, 'of 200')
