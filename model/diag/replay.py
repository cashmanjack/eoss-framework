"""CPU replay counts per query for the 24 cells: C = points in the Chebyshev ball of radius r (self included), S = Euclidean ball; every row of the file is a point and a query (what RTNN reads), float32 values.
Usage: python3 model/diag/replay.py PREP.json DATADIR OUTDIR   (writes OUTDIR/rep_<ds>_k<K>.npz, mode x)"""
import sys, os, json, numpy as np
from scipy.spatial import cKDTree
prep, D, O = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
for ds, i in prep.items():
    p = np.array(open(D + '/' + i['file']).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32).astype(np.float64); t = cKDTree(p)
    for K in (5, 50, 128):
        out = '%s/rep_%s_k%d.npz' % (O, ds, K)
        if os.path.exists(out): continue
        r = i['r99'][str(K)]
        C = t.query_ball_point(p, r, p=np.inf, return_length=True, workers=-1); S = t.query_ball_point(p, r, return_length=True, workers=-1)
        with open(out, 'xb') as f: np.savez(f, C=C.astype(np.int64), S=S.astype(np.int64))
        print(ds, K, len(p), C.mean(), S.mean(), flush=True)
