"""F727 tables: median over processes of the newest complete sweep files in /dev/shm/f727/raw."""
import glob, json, statistics as st
RAW = '/dev/shm/f727/raw'
def load(k):
    best = max(glob.glob(RAW + ('/%s_sweep_%s_*.jsonl' % (k, SC) if SC else '/%s_sweep_2*.jsonl' % k)), key=lambda f: (sum(1 for _ in open(f)), f))
    return best, [json.loads(l) for l in open(best)]
import sys
SC = sys.argv[1] if len(sys.argv) > 1 else None
for k in ('steady', 'one'):
    f, rows = load(k); print(k, f, len(rows), 'rows')
    print('  W |  1 SM thr  round/lat | TPC pair thr  lat | two TPCs thr  lat | pair/1SM two/1SM')
    for W in sorted({r['W'] for r in rows}):
        c = {}
        for p in ('sm', 'tpc', 'two'):
            v = [r for r in rows if r['W'] == W and r['place'] == p]
            thr = st.median([r['thr'] for r in v]); n = 1 if p == 'sm' else 2
            lat = n * W * 32 / n / (thr / n) / n if False else (W * 32 * n / thr if k == 'steady' else st.median([r['lat_med'] for r in v]))
            c[p] = (thr, lat, min(r['thr'] for r in v), max(r['thr'] for r in v), len(v))
        print(' %2d | %.5f %7.0f | %.5f %7.0f | %.5f %7.0f | %.2f %.2f   (spread sm %.5f..%.5f, tpc %.5f..%.5f, n %d)' % (W, *c['sm'][:2], *c['tpc'][:2], *c['two'][:2], c['tpc'][0] / c['sm'][0], c['two'][0] / c['sm'][0], c['sm'][2], c['sm'][3], c['tpc'][2], c['tpc'][3], c['sm'][4]))
