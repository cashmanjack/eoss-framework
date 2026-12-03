"""Blind prediction with model v2 (frozen, model/diag/model_v2_rtnn.py): RTNN kNN mode search time. CPU only, no GPU run. RULE.md revision 2.5.

    python3 -I model/blind_tools/blind_predict_v2.py DATA.csv --name NAME [--ks 5,50,128] [--gpu 1 | --sm 128] [--dry-run] [--no-push] [--no-commit]

Radius per K: the F245 rule (as blind_predict.py), at 6 significant digits. C: points of the source file in the Chebyshev ball of each point (the measure tool
checks that RTNN builds exactly these points). Writes model/blind/NAME/v2_predictions_<ts>.json and .md, commits and pushes. Run before any measurement."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'diag')]
import numpy as np
import blind_common as bc
import model_v2_rtnn as v2          # the frozen model, imported not copied
from scipy.spatial import cKDTree

def radius99(tree, pts, K, seed=5, nq=3000):                       # identical to blind_predict.radius99
    q = pts[np.random.default_rng(seed).choice(len(pts), min(nq, len(pts)), replace=False)]
    d, _ = tree.query(q, k=K + 1, workers=-1); return float(np.quantile(d[:, K], 0.99))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('--name', required=True); ap.add_argument('--ks', default='5,50,128')
    ap.add_argument('--gpu', default='1'); ap.add_argument('--sm', default=None); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--no-push', action='store_true'); ap.add_argument('--no-commit', action='store_true')
    a = ap.parse_args(); label = 'DRY RUN' if a.dry_run else 'BLIND'
    frozen = bc.verify_frozen_v2(); out = bc.out_dir(a.name, a.dry_run); bc.refuse_if_late(out, 'v2_predictions_')
    _, p32 = bc.read_source(a.data); pts = p32.astype(np.float64); N = len(pts); tree = cKDTree(pts); sm = bc.sm_for(a.gpu, a.sm)
    if v2.CLK != bc.CLK: raise SystemExit('model clock constant differs from the frozen 2.5e9')
    Ks = [int(k) for k in a.ks.split(',')]; ts = time.strftime('%Y%m%dT%H%M%S'); rows = {}
    for K in Ks:
        r = bc.six(radius99(tree, pts, K)); C = tree.query_ball_point(pts, r, p=np.inf, return_length=True, workers=-1)
        v = v2.predict(N, K, C, SM=sm); rows[str(K)] = dict(radius=r, **{k: bc.six(x) for k, x in v.items()})
        print('K %d radius %.6g mean C %.2f v2 predicted kNN search %.4f ms (throughput %.4f, chain %.4f, buffer %.4f)' % (K, r, v['mean_C'], v['ms'], v['thr_ms'], v['chain_ms'], v['buf_ms']), flush=True)
    doc = dict(label=label, name=a.name, ts=ts, data=os.path.basename(a.data), data_sha256_12=bc.sha12(a.data), N=N, ks=Ks, sm=sm, clk=bc.CLK, model='model v2 (model/FROZEN.md), RTNN kNN mode search time',
               frozen_v2_files_checked=len(frozen), rule_sha12=bc.sha12(os.path.join(bc.REPO, 'model', 'blind', 'RULE.md')), repo_head=bc.short_head(), tool_sha12=bc.sha12(os.path.abspath(__file__)), pred=rows)
    os.makedirs(out, exist_ok=True); pj = os.path.join(out, 'v2_predictions_%s.json' % ts); pm = pj[:-4] + 'md'
    with open(pj, 'x') as f: json.dump(doc, f, indent=1)
    with open(pm, 'x') as f:
        f.write('# %s: model v2 predictions for %s, %s, before any measurement\n\n' % (label, a.name, ts))
        if a.dry_run: f.write('**DRY RUN: the dataset was measured before. Tests the tools, not the model. Not a blind result.**\n\n')
        f.write('Data %s (%d points, sha256 prefix %s), SM %d, clock 2.5e9, RTNN kNN mode search time (ms).\n\n| K | radius | mean C | throughput | chain | buffer | predicted ms |\n|---|---|---|---|---|---|---|\n' % (doc['data'], N, doc['data_sha256_12'], sm))
        for K in Ks:
            v = rows[str(K)]; f.write('| %d | %.6g | %.2f | %.4f | %.4f | %.4f | %.4f |\n' % (K, v['radius'], v['mean_C'], v['thr_ms'], v['chain_ms'], v['buf_ms'], v['ms']))
    if a.no_commit: print('written (no commit):', pj); return
    print('COMMIT (v2 predictions):', bc.commit([pj, pm], '%s: model v2 predictions for %s (CPU only, before any measurement)' % (label, a.name), not a.no_push), flush=True)
main()
