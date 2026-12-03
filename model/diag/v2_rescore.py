"""Score the frozen v1 and v2 predictions against measured RTNN search times (median of the runs). CPU only.
Usage: python3 model/diag/v2_rescore.py PRED.json FAIR.jsonl [CORRECTED.jsonl ...]    later files override cells.
The three space separated sets are NEVER taken from the 2026-11-17 run (F604); they are scored only from a later file."""
import sys, os, json, numpy as np
pred = json.load(open(sys.argv[1])); meas = {}
for fn in sys.argv[2:]:
    for c in map(json.loads, open(fn)):
        if c['ds'].startswith('arkR') and os.path.basename(fn) == 'fair_20261117T231849.jsonl': continue
        runs = [r for r in c.get('rtnn', {}).get('runs', []) if r.get('rc') == 0]
        if not runs: continue
        want = next(p['radius'] for p in pred if (p['ds'], p['K']) == (c['ds'], c['K']))
        assert abs(c['rtnn']['radius'] / want - 1) < 1e-9, ('radius differs', c['ds'], c['K'])
        meas[(c['ds'], c['K'])] = float(np.median([r['search'] for r in runs]))
def row(name, rows, key):
    if not rows: return '| %s | 0 | - | - | - | - | - |' % name
    m = np.array([meas[(p['ds'], p['K'])] for p in rows]); y = np.array([p[key] for p in rows]); e = np.log(y / m)
    return '| %s | %d | %.1f | %.2f | %d | %.3f | %.3f |' % (name, len(rows), np.abs(y - m).mean(), np.abs(e).mean(), (np.abs(e) <= np.log(2)).sum(), np.corrcoef(y, m)[0, 1], np.corrcoef(np.log(y), np.log(m))[0, 1])
have = [p for p in pred if (p['ds'], p['K']) in meas]; good = [p for p in have if not p['ds'].startswith('arkR')]; ark = [p for p in have if p['ds'].startswith('arkR')]
print('Cells scored: %d of 24 (%d of the 9 corrected cells)\n' % (len(have), len(ark)))
print('| model, cells | n | mean abs error ms | mean abs ln error | within 2x | r (linear) | r (ln) |\n|---|---|---|---|---|---|---|')
for key, n in (('v1_ms', 'v1'), ('v2_ms', 'v2')):
    print(row(n + ', all scored', have, key)); print(row(n + ', five comma sets', good, key)); print(row(n + ', three corrected sets', ark, key))
print('\n| dataset | K | measured ms | v1 ms | v1 pred/meas | v2 ms | v2 pred/meas |\n|---|---|---|---|---|---|---|')
for p in pred:
    m = meas.get((p['ds'], p['K']))
    f = lambda k: '%.3g' % (p[k] / m) if m else '-'
    print('| %s | %d | %s | %.3f | %s | %.3f | %s |' % (p['ds'], p['K'], '%.3f' % m if m else 'not measured', p['v1_ms'], f('v1_ms'), p['v2_ms'], f('v2_ms')))
