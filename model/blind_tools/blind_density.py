"""Blind density rule: "RT beats hubs if p99 / median of the distance to the Kth neighbour is below T = 3". CPU only, from the dataset file alone. RULE.md revision 2.5.

    python3 -I model/blind_tools/blind_density.py DATA.csv --name NAME [--ks 5,50,128] [--dry-run] [--no-push] [--no-commit]

Per cell (K): 20,000 points drawn with seed 9 (all if fewer), distance to the Kth OTHER point (kd tree of the whole file, float32 values), ratio = 99th percentile / median,
as model/priorworks/dataset_shape.py. Writes model/blind/NAME/density_predictions_<ts>.json and .md, commits and pushes. Run before any measurement."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import blind_common as bc
from scipy.spatial import cKDTree
T, NQ, SEED = 3.0, 20000, 9
ORIGIN = ('T = 3 was chosen on 2026-12-03, before any blind dataset, from the six sets of F517 at K 50 (uniform 1M, dragon, Manuscript 1.1 to 1.5, where RT wins; '
          'Porto 1M, Gowalla, Glove 3D 5 to 58). The six were looked at after their results were known: T is not fitted blind and is not evidence on those sets.')
CLAIM = '"RT" is the faster of RTNN and TrueKNN, device scope as F247; "hubs" is CLOVER hubs.'

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('--name', required=True); ap.add_argument('--ks', default='5,50,128')
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--no-push', action='store_true'); ap.add_argument('--no-commit', action='store_true')
    a = ap.parse_args(); label = 'DRY RUN' if a.dry_run else 'BLIND'; out = bc.out_dir(a.name, a.dry_run); bc.refuse_if_late(out, 'density_predictions_')
    _, p32 = bc.read_source(a.data); pts = p32.astype(np.float64); N = len(pts); Ks = [int(k) for k in a.ks.split(',')]
    if N <= max(Ks): raise SystemExit('fewer points than K + 1')
    q = pts[np.random.default_rng(SEED).choice(N, min(NQ, N), replace=False)]; d, _ = cKDTree(pts).query(q, k=max(Ks) + 1, workers=-1); rows = {}
    for K in Ks:
        med, hi = float(np.median(d[:, K])), float(np.quantile(d[:, K], 0.99))
        ratio = hi / med if med > 0 else None                      # median 0: more than half the points have K copies; no call
        call = None if ratio is None else ('RT beats hubs' if ratio < T else 'hubs beats RT')
        rows[str(K)] = dict(median=bc.six(med), p99=bc.six(hi), ratio=None if ratio is None else bc.six(ratio), call=call)
        print('K %d: p99/median %s -> %s' % (K, rows[str(K)]['ratio'], call or 'no call (median distance 0)'), flush=True)
    ts = time.strftime('%Y%m%dT%H%M%S')
    doc = dict(label=label, name=a.name, ts=ts, data=os.path.basename(a.data), data_sha256_12=bc.sha12(a.data), N=N, ks=Ks, T=T, sample=min(NQ, N), seed=SEED, rule='RT beats hubs if p99/median is below T', meaning=CLAIM, T_origin=ORIGIN,
               rule_sha12=bc.sha12(os.path.join(bc.REPO, 'model', 'blind', 'RULE.md')), repo_head=bc.short_head(), tool_sha12=bc.sha12(os.path.abspath(__file__)), pred=rows)
    os.makedirs(out, exist_ok=True); pj = os.path.join(out, 'density_predictions_%s.json' % ts); pm = pj[:-4] + 'md'
    with open(pj, 'x') as f: json.dump(doc, f, indent=1)
    with open(pm, 'x') as f:
        f.write('# %s: density rule calls for %s, %s, before any measurement\n\n' % (label, a.name, ts))
        if a.dry_run: f.write('**DRY RUN: tests the tool, not the rule. Not a blind result.**\n\n')
        f.write('Data %s (%d points, sha256 prefix %s). Rule: RT beats hubs if p99 / median of the Kth neighbour distance is below T = %g. %s\n\n%s\n\n| K | median | p99 | ratio | call |\n|---|---|---|---|---|\n' % (doc['data'], N, doc['data_sha256_12'], T, CLAIM, ORIGIN))
        for K in Ks:
            v = rows[str(K)]; f.write('| %d | %s | %s | %s | %s |\n' % (K, v['median'], v['p99'], v['ratio'], v['call'] or 'no call'))
    if a.no_commit: print('written (no commit):', pj); return
    print('COMMIT (density calls):', bc.commit([pj, pm], '%s: density rule calls for %s (CPU only, before any measurement)' % (label, a.name), not a.no_push), flush=True)
main()
