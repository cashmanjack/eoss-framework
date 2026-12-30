"""Tables of the HwSw_2 run from /dev/shm/hwsw2/raw (latest row per config). /usr/bin/python3 table.py"""
import glob, json, os, sys
R = '/dev/shm/hwsw2/raw'
WLS = [('u100k', 'uniform 100,000 points, 262,144 queries'), ('u262', 'uniform 262,144 points, 262,144 queries'), ('u1m', 'uniform 1M points, 262,144 queries'), ('u4m', 'uniform 4M points, 262,144 queries'), ('u16m', 'uniform 16M points, 262,144 queries'), ('porto', 'Porto 1M points, 65,536 queries')]
def rows(w, side):
    d = {}
    for f in sorted(glob.glob('%s/row_%s_%s_*.json' % (R, w, side))): r = json.load(open(f)); d[r['cfg']] = r
    return d
for w, name in WLS:
    hw, sw = rows(w, 'hw'), rows(w, 'sw')
    if not hw: continue
    print('\n### %s (RTX 6000 Ada, ms, median of 3 processes of 10 launches; every query exact)' % name)
    print('| unit config | ms |\n|---|---|'); [print('| %s | %.4f |' % (c, r['ms'])) for c, r in hw.items()]
    print('\n| software config | ms |\n|---|---|'); [print('| %s | %.4f |' % (c, r['ms'])) for c, r in sw.items()]
    bh = min(hw.values(), key=lambda r: r['ms']); bs = min(sw.values(), key=lambda r: r['ms'])
    plain_h = min(r['ms'] for c, r in hw.items() if c in ('s', 'q')); plain_s = min(r['ms'] for c, r in sw.items() if '_plain_' in c)
    print('\nbest unit %s %.4f ms (plain best %.4f); best software %s %.4f ms (plain best %.4f); **software / unit = %.2f** (plain best / plain best = %.2f)' % (bh['cfg'], bh['ms'], plain_h, bs['cfg'], bs['ms'], plain_s, bs['ms'] / bh['ms'], plain_s / plain_h))
    f = sorted(glob.glob('%s/energy_%s_*.json' % (R, w)))
    if f:
        e = json.load(open(f[-1])); c = e['clear']
        print('energy (6 s windows, NVML power integral, gross uJ per query, net of the output clear alone %.3f uJ per query):' % c['uJ_per_query'])
        for s in ('hw', 'sw'): print('  %s %s: %.0f W, gross %.3f, kernel only %.3f' % (s, e[s]['cfg'], e[s]['W'], e[s]['gross_uJ_per_query'], e[s]['gross_uJ_per_query'] - c['uJ_per_query']))
        print('  software / unit kernel only = %.2f' % ((e['sw']['gross_uJ_per_query'] - c['uJ_per_query']) / (e['hw']['gross_uJ_per_query'] - c['uJ_per_query'])))
