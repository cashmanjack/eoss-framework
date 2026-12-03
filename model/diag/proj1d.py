"""Check of the reader fault: RTNN parses points with sscanf "%lf,%lf,%lf"; on a space separated file only x is read. Counts per query for the x only projection (y = z = constant) against the recorder, per query.
Usage: python3 model/diag/proj1d.py PREP.json DATADIR OUTDIR RAWDIR"""
import sys, json, glob, gzip, numpy as np
prep, D, O, RAW = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4]
for ds in ('arkR_gowalla', 'arkR_glove3d', 'arkR_manuscript'):
    x = np.array(open(D + '/' + prep[ds]['file']).read().split(), np.float64).reshape(-1, 3)[:, 0].astype(np.float32).astype(np.float64); s = np.sort(x)
    for K in (5, 50, 128):
        r = prep[ds]['r99'][str(K)]; C = np.searchsorted(s, x + r, 'right') - np.searchsorted(s, x - r, 'left')
        h = np.frombuffer(gzip.open(sorted(glob.glob('%s/cnt_%s_k%d_*.gz' % (RAW, ds, K)))[-1]).read(), np.uint32)
        with open('%s/proj_%s_k%d.npy' % (O, ds, K), 'wb') as f: np.save(f, C)
        print(ds, K, 'x only count %.1f recorder %.1f ratio %.3f per query corr %.4f' % (C.mean(), h.mean(), h.mean() / C.mean(), np.corrcoef(C, h)[0, 1]), flush=True)
