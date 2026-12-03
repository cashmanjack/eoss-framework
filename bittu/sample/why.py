"""Post hoc, from the raw files of run_synth.py (no GPU): per warp start, end and group time at one warp count.
    why.py OUTDIR TIMESTAMP W        start and end are relative to the earliest start of the launch (median over launches 2 to 11); order = issue order of the start clock reads"""
import json, statistics as st, sys
d, ts, W = sys.argv[1], sys.argv[2], int(sys.argv[3])
for tag in ('d1', 'd2', 'd3', 'miss'):
    for name in ('clk', 'smp0', 'smp%d' % (W - 1)):
        j = json.load(open('%s/s1_w%d_%s_%s_%s.json' % (d, W, tag, name, ts)))
        L = [l['per_block'][0]['warp_clk'] for l in j['launches'][1:]]
        if name == 'clk':
            s = [st.median(x[w][0] - min(y[0] for y in x) for x in L) for w in range(W)]
            e = [st.median(x[w][1] - min(y[0] for y in x) for x in L) for w in range(W)]
            t = [st.median(x[w][1] - x[w][0] for x in L) for w in range(W)]
            rk = sorted(range(W), key=lambda w: s[w])
            print(tag, 'clock build: start by warp', [int(v) for v in s]); print(tag, '             end by warp  ', [int(v) for v in e]); print(tag, '             time by warp ', [int(v) for v in t])
            print(tag, '             warps in start order', rk, '| time sorted', [int(v) for v in sorted(t)])
        else:
            w = int(name[3:]); print(tag, name, 'sampled warp time', int(st.median(x[w][1] - x[w][0] for x in L)), '| min max over launches', min(x[w][1] - x[w][0] for x in L), max(x[w][1] - x[w][0] for x in L))
