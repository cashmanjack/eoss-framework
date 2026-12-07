"""F802 base cost microbenchmark analysis. python3 analyze_5090_batch11_base.py WORKDIR NSM. Per arm and launch size: event ms (median of 10), in kernel span (globaltimer, first warp start to last warp end, median over calibration launches), SM clock (clock64 over globaltimer), cycles per ray per SM from events and from the span, launch overhead = event minus span."""
import glob, json, sys, numpy as np, statistics as st
W = sys.argv[1]; NSM = int(sys.argv[2]); arms = ['bmiss', 'bhit', 'smiss', 'shit', 'rand']; sizes = [32, 1024, 32768, 1048576, 4194304]
R = {}
for a in arms:
    print('arm', a)
    print('  %9s %9s %9s %7s %12s %12s %9s' % ('rays', 'event_us', 'span_us', 'GHz', 'cyc/ray/SM ev', 'cyc/ray/SM sp', 'ovh_us'))
    for n in sizes:
        f = glob.glob('%s/sat_%s_n%d_2*.json' % (W, a, n))[0]; j = json.load(open(f)); s = j['sat']
        x = np.fromfile(j['verify'], np.uint32).reshape(-1, 4)
        if x[:, 0].sum(): print('WARNING hits', a, n, x[:, 0].sum())
        ev = st.median(s['ms']) * 1e3; nw = s['ncalw']; c = np.array(s['cal'], float).reshape(-1, nw, 4)
        span = st.median(float(k[:, 3].max() - k[:, 2].min()) for k in c) / 1e3; ghz = float(np.median((c[..., 1] - c[..., 0]) / (c[..., 3] - c[..., 2])))
        R[a, n] = dict(ev=ev, span=span, ghz=ghz, cev=ev * 1e-6 * ghz * 1e9 * NSM / n, csp=span * 1e-6 * ghz * 1e9 * NSM / n, ovh=ev - span)
        r = R[a, n]; print('  %9d %9.2f %9.2f %7.3f %12.2f %12.2f %9.2f' % (n, r['ev'], r['span'], r['ghz'], r['cev'], r['csp'], r['ovh']))
    j = json.load(open(glob.glob('%s/sat_%s_n4194304_2*.json' % (W, a))[0])); cy = j['warp'][0]['cyc']; print('  one warp (identical lanes, ray 7) trace cycles: median of %d after the first: %.0f (all %s)' % (len(cy) - 1, st.median(cy[1:]), cy))
print('per extra stub candidate (S minus B)/15, saturation 4,194,304 rays: hit arms %.3f, event basis %.3f' % ((R['shit', 4194304]['csp'] - R['bhit', 4194304]['csp']) / 15, (R['shit', 4194304]['cev'] - R['bhit', 4194304]['cev']) / 15))
print('B_hit minus B_miss (one stub call plus the box entry): %.3f cyc/ray/SM' % (R['bhit', 4194304]['csp'] - R['bmiss', 4194304]['csp']))
