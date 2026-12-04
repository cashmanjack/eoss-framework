"""All 24 cells. usage: python3 run_counts.py RTNN_BIN WALK_BIN DATADIR OUT.json"""
import os, sys, json
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from counts import counts
prep = json.load(open(H + '/../diag/fair_prep.json')); out = []
for ds, i in prep.items():
    f = i['file'].replace('arkR_', 'arkRc_').replace('.txt', '.csv') if ds.startswith('arkR') else i['file']
    for K in (5, 50, 128):
        c = counts(sys.argv[1], sys.argv[2], sys.argv[3] + '/' + f, i['r99'][str(K)]); out.append(dict(ds=ds, K=K, **c))
        print(ds, K, {k: round(v, 1) if isinstance(v, float) else v for k, v in c.items()}, flush=True)
json.dump(out, open(sys.argv[4], 'x'), indent=1)
