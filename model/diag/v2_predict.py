"""v1 and v2 predictions for the 24 fair table cells with every dataset read as 3D (what a comma separated file gives RTNN). CPU only. Writes OUT.json (mode x).
Usage: python3 model/diag/v2_predict.py PREP.json DATADIR OUT.json"""
import sys, os, json, numpy as np
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + '/../priorworks']
import model_v1_rtnn as v1, model_v2_rtnn as v2
prep, D = json.load(open(sys.argv[1])), sys.argv[2]; out = []
for ds, i in prep.items():
    p = np.array(open(D + '/' + i['file']).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32).astype(np.float64); t = cKDTree(p); n = i['N']
    for K in (5, 50, 128):
        r = i['r99'][str(K)]
        C = t.query_ball_point(p, r, p=np.inf, return_length=True, workers=-1); S = t.query_ball_point(p, r, return_length=True, workers=-1)
        m2 = v2.predict(len(p), K, C)
        # v1 as scored in F250: the first N rows of the file, early stop rule
        out.append(dict(ds=ds, K=K, radius=r, rows=len(p), v1_ms=v1.predict(n, K, C[:n].astype(float), S[:n].astype(float))['ms'], v2_ms=m2['ms'], v2=m2))
        print(ds, K, 'v1 %.3f v2 %.3f chain %.3f mean C %.1f' % (out[-1]['v1_ms'], m2['ms'], m2['chain_ms'], m2['mean_C']), flush=True)
with open(sys.argv[3], 'x') as f: json.dump(out, f, indent=1)
