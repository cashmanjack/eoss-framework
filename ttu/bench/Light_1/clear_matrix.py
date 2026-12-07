"""F722: the same six cells with the output fill before the timed launches treated alike. Conditions: asym = as F721 (ours filled before every timed launch, OptiX not), both = both filled, none = neither (ours: first and last launch only).
Kinds chldR (compact rays) and chld (F721 light kernel). Every run is compared with OptiX on every ray; smallest launch first (hit and miss rays) per kind. set -o pipefail; never piped."""
import importlib.util, json, os, sys
_sp = importlib.util.spec_from_file_location('light_run', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')); L = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(L)
S = L.S; g = (142, 16, 14)
COND = {'asym': {}, 'both': {'LIGHT_OXCLEAR': '1'}, 'none': {'LIGHT_NOCLEAR': '1'}}
PLAN = [('chldR', 'asym', 2), ('chldR', 'both', 2), ('chldR', 'none', 2), ('chld', 'both', 1), ('chld', 'none', 1)]
rows = []
for kind in ('chldR', 'chld'):
    for sc in S.SCENES: L.small(kind, sc, g[1])
for kind, cond, procs in PLAN:
    for p in range(procs):
        cells = [(sc, k) for sc in S.SCENES for k in ('rnd', 'cam')]
        for sc, k in (cells if p % 2 == 0 else cells[::-1]):
            for v in ('LIGHT_OXCLEAR', 'LIGHT_NOCLEAR'): os.environ.pop(v, None)
            os.environ.update(COND[cond])
            r = L.unit(kind, sc, k, g); r['cond'] = cond; rows.append(r)
json.dump(rows, open('%s/clear_matrix_%s.json' % (L.RAW, S.stamp()), 'x'))
for r in rows: print('SUM %s %s %s %s ours %.4f optix %.4f ratio %.3f' % (r['kind'], r['cond'], r['scene'], r['raykind'], r['ours_ms'], r['optix_ms'], r['ours_ms'] / r['optix_ms']))
