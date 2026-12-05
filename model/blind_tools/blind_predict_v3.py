"""Blind prediction with model v3 (frozen, model/v3/model_v3_rtnn.py): RTNN kNN mode search time, the PRIMARY RTNN row (RULE.md revision 2.8).

    python3 -I model/blind_tools/blind_predict_v3.py DATA.csv --name NAME [--ks 5,50,128] [--gpu 1] [--sm 142] [--dry-run] [--no-push] [--no-commit]

Radius per K: the F245 rule at 6 significant digits (as blind_predict_v2.py). Counts: the frozen model/v3/counts.py builds RTNN's own tree with the clean dump build (OptiX
only, NOTHING TIMED, the process is stopped once the dump is complete) and walks it on the CPU (frozen walk.cpp, 20,000 sampled points). Writes
model/blind/NAME/v3_predictions_<ts>.json and .md, commits and pushes. Run before any measurement. counts.py sets a tethys OptiX library path; it is not edited: the
build is called through a wrapper that sets this machine's library path."""
import os, sys, json, time, argparse, subprocess, tempfile, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'v3')]
import numpy as np
from scipy.spatial import cKDTree
import blind_common as bc
import model_v3_rtnn as v3          # the frozen model, imported not copied
import counts as v3counts           # the frozen count tool

def radius99(tree, pts, K, seed=5, nq=3000):                       # identical to blind_predict_v2.radius99
    q = pts[np.random.default_rng(seed).choice(len(pts), min(nq, len(pts)), replace=False)]
    d, _ = tree.query(q, k=K + 1, workers=-1); return float(np.quantile(d[:, K], 0.99))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('--name', required=True); ap.add_argument('--ks', default='5,50,128')
    ap.add_argument('--gpu', default='1'); ap.add_argument('--sm', default=None); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--no-push', action='store_true'); ap.add_argument('--no-commit', action='store_true')
    a = ap.parse_args(); label = 'DRY RUN' if a.dry_run else 'BLIND'
    frozen = bc.verify_frozen_v3(); out = bc.out_dir(a.name, a.dry_run); bc.refuse_if_late(out, 'v3_predictions_')
    exe = bc.clean_rtnn(50); build = bc.require_clean(exe); sm = bc.sm_for(a.gpu, a.sm)
    os.environ['BASE_GPU'] = a.gpu; sys.path.insert(0, os.path.join(bc.REPO, 'ttu', 'bench', 'Base_1')); import base_common as B
    d = tempfile.mkdtemp(prefix='v3tool_', dir='/dev/shm')
    try:
        walk = d + '/walk'; subprocess.run(['g++', '-O2', '-fopenmp', '-o', walk, os.path.join(bc.REPO, 'model', 'v3', 'walk.cpp')], check=True)
        wrap = d + '/rtnn.sh'
        with open(wrap, 'w') as f: f.write('#!/bin/sh\nexport LD_LIBRARY_PATH="%s"\nexec "%s" "$@"\n' % (B.env().get('LD_LIBRARY_PATH', ''), exe))
        os.chmod(wrap, 0o755)
        comma = d + '/data_comma.csv'; p32 = bc.to_comma(a.data, comma); pts = p32.astype(np.float64); N = len(pts); tree = cKDTree(pts)
        Ks = [int(k) for k in a.ks.split(',')]; ts = time.strftime('%Y%m%dT%H%M%S'); rows = {}
        for K in Ks:
            r = bc.six(radius99(tree, pts, K)); c = v3counts.counts(wrap, walk, comma, r, a.gpu)
            if c['primsum'] != N or c['rows'] != N: raise SystemExit('counts: the slots do not hold every point: refusing')
            v = v3.predict(N, K, c['n_mean'], c['l_mean'], c['q_mean'], c['nl_max'], SM=sm)
            rows[str(K)] = dict(radius=r, **{k: bc.six(x) for k, x in v.items()}, counts={k: bc.six(x) for k, x in c.items()})
            print('K %d radius %.6g n %.2f l %.2f q %.2f v3 predicted kNN search %.4f ms' % (K, r, c['n_mean'], c['l_mean'], c['q_mean'], v['ms']), flush=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    doc = dict(label=label, name=a.name, ts=ts, data=os.path.basename(a.data), data_sha256_12=bc.sha12(a.data), N=N, ks=Ks, sm=sm, model='model v3 (model/FROZEN.md), RTNN kNN mode search time: PRIMARY RTNN row',
               frozen_v3_files_checked=len(frozen), rtnn_build=build, rule_sha12=bc.sha12(os.path.join(bc.REPO, 'model', 'blind', 'RULE.md')), repo_head=bc.short_head(), tool_sha12=bc.sha12(os.path.abspath(__file__)), pred=rows)
    os.makedirs(out, exist_ok=True); pj = os.path.join(out, 'v3_predictions_%s.json' % ts); pm = pj[:-4] + 'md'
    with open(pj, 'x') as f: json.dump(doc, f, indent=1)
    with open(pm, 'x') as f:
        f.write('# %s: model v3 (PRIMARY RTNN row) predictions for %s, %s, before any measurement\n\n' % (label, a.name, ts))
        if a.dry_run: f.write('**DRY RUN: the dataset was measured before. Tests the tools, not the model. Not a blind result.**\n\n')
        f.write('Data %s (%d points, sha256 prefix %s), SM %d, RTNN kNN mode search time (ms).\n\n| K | radius | nodes | leaf slots | candidates | predicted ms |\n|---|---|---|---|---|---|\n' % (doc['data'], N, doc['data_sha256_12'], sm))
        for K in Ks:
            v = rows[str(K)]; c = v['counts']; f.write('| %d | %.6g | %.2f | %.2f | %.2f | %.4f |\n' % (K, v['radius'], c['n_mean'], c['l_mean'], c['q_mean'], v['ms']))
    if a.no_commit: print('written (no commit):', pj); return
    print('COMMIT (v3 predictions):', bc.commit([pj, pm], '%s: model v3 predictions for %s (nothing timed, before any measurement)' % (label, a.name), not a.no_push))
main()
