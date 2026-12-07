"""F678: per arm table for the pgfew anomaly (other TPCs, random rays, light kernel). pgfew_table.py DIR GROUP  (DIR holds conc_<group>_*.json and clk csv; python3 with numpy)"""
import statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import conc3_analyze as A
d, g = sys.argv[1:3]; res, alone, launches = A.analyze(d, g); rows = A.rows_of(d, g)
al = [x for a in alone['soup100000'] for x in launches(a)]
print('alone rays/us median %.1f, SM clock %d MHz' % (st.median(x[0] for x in al), st.median(x[1] for x in al)))
for (sc, n), v in sorted(res.items(), key=lambda kv: kv[0][1]):
    arm = [r for r in rows if r['config'] == n]; ln = st.median(x for r in arm for x in r['lines_per_s']) / 1e9; lat = st.median([x for r in arm for x in r.get('lat_cyc', [])] or [float('nan')])
    print('%-16s matched %.3f paired %.3f  rt %7.1f rays/us  stream %6.2f G lines/s  load latency %6.0f cyc  compute x alone %.3f  reps %d wrong %d' % (n, st.median(v['matched']), st.median(v['paired']), st.median(r['rays_per_us'] for r in arm), ln, lat, st.median(r['compute_with_rt'] / r['compute_alone'] for r in arm), len(arm), v['wrong']))
