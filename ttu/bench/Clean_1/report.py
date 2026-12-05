"""Tables from the 24 cell raw file (CPU). Winners, and the frozen v1, v2, v3 predictions scored on the table values and on the clean times (nothing refitted).
    /usr/bin/python3 report.py CELLS.jsonl"""
import json, os, re, statistics as st, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
med = st.median
NAMES = {'3droad': '3DRoad', 'porto1m': 'Porto 1M', 'uni1m': 'uniform 1M', 'bunny': 'bunny', 'dragon': 'dragon', 'arkR_gowalla': 'Gowalla', 'arkR_glove3d': 'Glove 3D', 'arkR_manuscript': 'Manuscript'}
cells = [json.loads(l) for l in open(sys.argv[1])]
assert len(cells) == 24
table = {}
for l in open(os.path.join(ROOT, 'model', 'priorworks', 'results_fair_table.md')):
    p = [x.strip() for x in l.split('|')]
    if len(p) > 10 and p[1] in NAMES.values() and p[3].isdigit() and (p[1], int(p[3])) not in table:   # the first (current) table only
        table[(p[1], int(p[3]))] = dict(hubs=float(p[4]), rtnn=float(p[6]), tk=float(p[7]))
assert len(table) == 24
raw = {}
for fn in ('fair_20261117T231849.jsonl', 'comma_20261203T100738.jsonl'):
    for c in map(json.loads, open(os.path.join(ROOT, 'notes', 'q40', fn))):
        if c['ds'].startswith('arkR') and fn.startswith('fair'): continue
        raw[(c['ds'], c['K'])] = med(x['search'] for x in (c['rtnn']['runs'] if 'rtnn' in c else c['runs']) if x.get('rc', 0) == 0)


def count(rtnn, hubs):
    within = wins = 0; fastest = {}; flips = {}
    for k in table:
        v = dict(hubs=hubs[k], rtnn=rtnn[k], tk=table[k]['tk'])
        b = min(v, key=v.get); fastest[k] = b; within += v['hubs'] <= 2 * v[b]; wins += v['rtnn'] < v['hubs']
    return within, wins, fastest


C = {(NAMES[c['ds']], c['K']): c for c in cells}
T_h = {k: v['hubs'] for k, v in table.items()}; T_r = {k: v['rtnn'] for k, v in table.items()}
N_r = {k: med(x['total_dev'] for x in C[k]['runs']['clean']) for k in table}
N_h = {k: med(C[k]['hubs_ms']) for k in table}
print('| dataset | K | hubs table / today | RTNN device: table value | table binary today | clean build | clean/table binary (search) | RTNN/hubs clean | all queries exact | full lists exact | short lists |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
ratios = []
for k in table:
    c = C[k]; e = c['exact']
    s = med(x['search'] for x in c['runs']['clean']) / med(x['search'] for x in c['runs']['table']); ratios.append((s, k))
    print('| %s | %d | %.1f / %.1f | %.1f | %.1f | %.1f | %.3f | %.2f | %.3f %% | %s | %.2f %% |' % (k[0], k[1], T_h[k], N_h[k], T_r[k], med(x['total_dev'] for x in c['runs']['table']), N_r[k], s, N_r[k] / N_h[k],
          100 * e['exact_all'] / e['queries'], 'all %d' % e['full'] if e['full_exact'] == e['full'] else '%d of %d' % (e['full_exact'], e['full']), 100 * e['short'] / e['queries']))
print('\nclean/table binary search: min %.3f %s, max %.3f %s, outside 0.97 to 1.03: %s' % (min(ratios)[0], min(ratios)[1], max(ratios)[0], max(ratios)[1], [(k, round(r, 3)) for r, k in ratios if not 0.97 <= r <= 1.03]))
tb = [med(x['total_dev'] for x in C[k]['runs']['table']) / T_r[k] for k in table]
print('table binary today / table value (device): %.3f to %.3f, median %.3f' % (min(tb), max(tb), med(tb)))
for k in table:
    r = med(x['total_dev'] for x in C[k]['runs']['table']) / T_r[k]
    if not 0.95 <= r <= 1.05: print('   outside 0.95 to 1.05: %s K %d %.3f' % (k + (r,)))
short = all(C[k]['exact']['short_exact'] == C[k]['exact']['short'] for k in table); print('short lists hold every true neighbor inside r in every cell:', short)
base = count(T_r, T_h)
for label, r, h in (('table values', T_r, T_h), ('clean RTNN, table hubs', N_r, T_h), ('clean RTNN, hubs today', N_r, N_h)):
    w, wins, f = count(r, h)
    print('%-24s hubs fastest or within 2x: %d of 24; RTNN faster than hubs on %d; fastest label changes against the table: %s; RTNN/hubs flips: %s' % (label, w, wins,
          [(k, base[2][k], f[k]) for k in table if f[k] != base[2][k]] or 'none', [k for k in table if (r[k] < h[k]) != (T_r[k] < T_h[k])] or 'none'))
pr = {k: [med(x['search'] for x in C[k]['runs']['probe']) / med(x['search'] for x in C[k]['runs']['clean']), med(x['total_dev'] for x in C[k]['runs']['probe']) / N_r[k]] for k in table if k[1] == 50}
print('probe build (off) / clean, K 50, search time:', {k[0]: round(v[0], 3) for k, v in pr.items()})
# frozen models, search compute time, nothing refitted
v12 = {(NAMES[p['ds']], p['K']): p for p in json.load(open(os.path.join(ROOT, 'model', 'diag', 'v2_predictions_24.json')))}
v3 = {(NAMES[p['ds']], p['K']): p for p in json.load(open(os.path.join(ROOT, 'model', 'v3', 'v3_predictions_24.json')))}
told = {(NAMES[d], K): v for (d, K), v in raw.items()}
tnew = {k: med(x['search'] for x in C[k]['runs']['clean']) for k in table}
print('\n| model | times | mean abs ln error | within 2x | mean abs error ms |\n|---|---|---|---|---|')
for name, pred in (('v1', {k: v12[k]['v1_ms'] for k in table}), ('v2', {k: v12[k]['v2_ms'] for k in table}), ('v3 (in sample)', {k: v3[k]['ms'] for k in table})):
    for lab, t in (('table', told), ('clean', tnew)):
        p = np.array([pred[k] for k in table]); m = np.array([t[k] for k in table]); e = np.abs(np.log(p / m))
        print('| %s | %s | %.3f | %d of 24 | %.1f |' % (name, lab, e.mean(), (e <= np.log(2)).sum(), np.abs(p - m).mean()))
r = np.array([tnew[k] / told[k] for k in table]); print('\nclean search / table search: median %.3f, geometric mean %.3f, range %.3f to %.3f' % (np.median(r), np.exp(np.log(r).mean()), r.min(), r.max()))
