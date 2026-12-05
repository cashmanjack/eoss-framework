"""The fair table with RTNN at its best setting, old column kept (CPU). /usr/bin/python3 best_report.py BEST.jsonl BEST2.jsonl"""
import json, os, statistics as st, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
SCOPE = ('sort and/or partition queries', 'create and upload geometry', 'search compute', 'initial traversal', 'gas-sort queries init', 'gas-sort queries', 'gather queries')
NAMES = {'3droad': '3DRoad', 'porto1m': 'Porto 1M', 'uni1m': 'uniform 1M', 'bunny': 'bunny', 'dragon': 'dragon', 'arkR_gowalla': 'Gowalla', 'arkR_glove3d': 'Glove 3D', 'arkR_manuscript': 'Manuscript'}
table = {}
for l in open(os.path.join(ROOT, 'model', 'priorworks', 'results_fair_table.md')):
    p = [x.strip() for x in l.split('|')]
    if len(p) > 10 and p[1] in NAMES.values() and p[3].isdigit() and (p[1], int(p[3])) not in table:
        table[(p[1], int(p[3]))] = dict(hubs=float(p[4]), rtnn=float(p[6]), tk=float(p[7]))
assert len(table) == 24
S = {}
for fn in sys.argv[1:]:
    for c in map(json.loads, open(fn)):
        for s, v in c['settings'].items():
            if not v['runs']: continue
            e = v['exact']
            S.setdefault((NAMES[c['ds']], c['K']), {})[s] = dict(ms=st.median(sum(x.get(k, 0) for k in SCOPE) for x in v['runs']), wrong=e['full'] - e['full_exact'] + e['short'] - e['short_exact'], full=e['full'])
def count(r):
    within = wins = 0; w = {}
    for k, t in table.items():
        v = dict(hubs=t['hubs'], rtnn=r[k], tk=t['tk']); b = min(v, key=v.get); w[k] = b; within += t['hubs'] <= 2 * v[b]; wins += r[k] < t['hubs']
    return within, wins, w
old = {k: t['rtnn'] for k, t in table.items()}
print('| cell | hubs | RTNN, table (p0 s0) | p0 s0 today | best strictly exact setting | ms | fastest measured with a few wrong lists | ms | wrong lists | RTNN best exact / hubs |\n|---|---|---|---|---|---|---|---|---|---|')
strict, near = dict(old), dict(old)
for k in table:
    if k not in S: continue
    ex = {s: v for s, v in S[k].items() if v['wrong'] == 0}; bx = min(ex, key=lambda s: ex[s]['ms'])
    al = min(S[k], key=lambda s: S[k][s]['ms'])
    # keep the table's own measurement scale: apply today's ratio of setting to p0 s0 to the table value
    strict[k] = old[k] * ex[bx]['ms'] / S[k]['p0s0']['ms']; near[k] = old[k] * S[k][al]['ms'] / S[k]['p0s0']['ms']
    print('| %s K %d | %.1f | %.1f | %.1f | %s | %.1f | %s | %s | %s | %.2f |' % (k + (table[k]['hubs'], old[k], S[k]['p0s0']['ms'], bx, ex[bx]['ms'], al if S[k][al]['wrong'] else '-', '%.1f' % S[k][al]['ms'] if S[k][al]['wrong'] else '-', S[k][al]['wrong'] if S[k][al]['wrong'] else '-', ex[bx]['ms'] / table[k]['hubs'])))
print()
base = count(old)
for label, r in (('old column', old), ('best strictly exact (today\'s ratio applied to the table value)', strict), ('same, measured ms of today', {k: (min(v['ms'] for v in S[k].values() if v['wrong'] == 0) if k in S else old[k]) for k in table}), ('allowing a few wrong lists, measured ms', {k: (min(v['ms'] for v in S[k].values()) if k in S else old[k]) for k in table})):
    w, wins, f = count(r)
    print('%s: hubs fastest or within 2x %d of 24; RTNN faster than hubs on %d; RTNN against hubs flips %s; fastest label changes %s' % (label, w, wins, [k for k in table if (r[k] < table[k]['hubs']) != (old[k] < table[k]['hubs'])] or 'none', [(k, base[2][k], f[k]) for k in table if f[k] != base[2][k]] or 'none'))
