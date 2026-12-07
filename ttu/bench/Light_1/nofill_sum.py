import json, glob, statistics as st, sys
f = sorted(glob.glob('/dev/shm/light_raw/nofill_f720_*.json'))[-1]; rows = json.load(open(f)); print(f)
def m(sc, k, who, nc): 
    v = [r['ms'] for r in rows if r['scene'] == sc and r['raykind'] == k and r['who'] == who and r['noclear'] == nc]; return st.median(v), v
def ox(sc, k, who): return st.median([r['optix_ms'] for r in rows if r['scene'] == sc and r['raykind'] == k and r['who'] == who])
print('wrong rays unit:', sum(r['wrong'] for r in rows if not r['who'].startswith('sw')), '| software max wrong per cell:', max(r['wrong'] for r in rows if r['who'].startswith('sw')))
print('%-12s %-4s | base fill / nofill (change) | chldR nofill | OptiX | sw v3 leaf1 clear / noclear | sw v0 clear / noclear | sw1(nc)/chldR | sw1(nc)/OptiX | sw1(nc)/base(fill)' % ('scene', 'rays'))
for sc in ('soup:100000', 'soup:1000000', 'soup:8000000'):
    for k in ('rnd', 'cam'):
        b1, bv1 = m(sc, k, 'base', False); b0, _ = m(sc, k, 'base', True); c, cv = m(sc, k, 'chldR', True); o = ox(sc, k, 'chldR')
        s1, _ = m(sc, k, 'sw_v3_leaf1', False); s1n, sv = m(sc, k, 'sw_v3_leaf1', True); s0, _ = m(sc, k, 'sw_v0_leaf4', False); s0n, _ = m(sc, k, 'sw_v0_leaf4', True)
        print('%-12s %-4s | %.3f / %.3f (%+.1f%%) | %.3f (%.3f..%.3f) | %.3f | %.3f / %.3f (%+.1f%%) | %.3f / %.3f (%+.1f%%) | %.2f | %.2f | %.2f' % (sc, k, b1, b0, 100 * (b0 / b1 - 1), c, min(cv), max(cv), o, s1, s1n, 100 * (s1n / s1 - 1), s0, s0n, 100 * (s0n / s0 - 1), s1n / c, s1n / o, s1n / b1))
