"""F722 sweep: chldR (compact rays) cam rays on soup 1M and 8M for other launch shapes and ray orders. Same checks as run.py: build, check_seq, stage 0 gate, small (hit and miss rays, rnd and cam), exact vs OptiX on every ray.
    /usr/bin/python3 sweep_coh.py   (set -o pipefail; never piped)"""
import importlib.util, json, os, sys
_sp = importlib.util.spec_from_file_location('light_run', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')); L = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(L)
S = L.S
CASES = [('chldR', (142, 16, 7)), ('chldR', (142, 12, 18)), ('chldR', (142, 8, 28)), ('chldRP', (142, 16, 14))]
rows = []
for kind, g in CASES:
    for x in ((1, g[1], 1), g): L.build(kind, x); L.gate(kind, x)
    L.small(kind, 'soup:100000', g[1])
    for sc in ('soup:1000000', 'soup:8000000', 'soup:100000'):
        for rep in range(2):
            r = L.unit(kind, sc, 'cam', g); rows.append(r)
json.dump(rows, open('%s/sweep_coh_%s.json' % (L.RAW, S.stamp()), 'x'))
for r in rows: print('SUM %s %s G%d W%d R%d ours %.4f optix %.4f ratio %.3f' % (r['kind'], r['scene'], *r['g'], r['ours_ms'], r['optix_ms'], r['ours_ms'] / r['optix_ms']))
