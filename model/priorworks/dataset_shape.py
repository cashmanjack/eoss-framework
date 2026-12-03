"""Shape of the fair table point sets, measured from the files (every row of the file RTNN reads; float32). CPU only.
Usage: python3 model/priorworks/dataset_shape.py PREP.json DATADIR"""
import sys, json, numpy as np
from scipy.spatial import cKDTree
prep, D = json.load(open(sys.argv[1])), sys.argv[2]
print('| dataset | rows | axis std ratios (PCA) | local dimension (median, 8th to 128th neighbour) | points with a coincident twin | largest copy count | r50 spread p99/p50 | p50/p1 | mean points in the r99 cube / K, at K 50 |\n|---|---|---|---|---|---|---|---|---|')
for ds, name in (('uni1m', 'uniform 1M'), ('dragon', 'dragon'), ('arkR_manuscript', 'Manuscript'), ('porto1m', 'Porto 1M'), ('arkR_gowalla', 'Gowalla'), ('arkR_glove3d', 'Glove 3D'), ('3droad', '3DRoad'), ('bunny', 'bunny')):
    p = np.array(open(D + '/' + prep[ds]['file']).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32).astype(np.float64); t = cKDTree(p)
    s = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(p.T)), 0))[::-1]
    _, c = np.unique(p, axis=0, return_counts=True)
    q = p[np.random.default_rng(9).choice(len(p), 20000, replace=False)]
    d, _ = t.query(q, k=129, workers=-1); r8, r50, r128 = d[:, 8], d[:, 50], d[:, 128]
    m = (r8 > 0) & (r128 > r8); dim = np.median(np.log(16) / np.log(r128[m] / r8[m]))
    cube = t.query_ball_point(q, prep[ds]['r99']['50'], p=np.inf, return_length=True, workers=-1).mean()
    a, b, hi = np.quantile(r50, [0.01, 0.5, 0.99])
    print('| %s | %d | 1 : %.2f : %.3f | %.2f | %.1f %% | %d | %.1f | %s | %.1f |' % (name, len(p), s[1] / s[0], s[2] / s[0], dim, 100 * c[c > 1].sum() / len(p), c.max(), hi / b, '%.1f' % (b / a) if a > 0 else 'p1 is 0', cube / 50), flush=True)
