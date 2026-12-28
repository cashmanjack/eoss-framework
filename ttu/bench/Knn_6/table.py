"""Table of the CLOVER scope run (ms, median of the 10 warm calls after one discarded). Reads the raw json of /local/scratch/a/cashman3/raw/knn4 (latest per input). /usr/bin/python3 table.py"""
import glob, json, os, statistics as st
R = '/local/scratch/a/cashman3/raw/knn4'
def last(p):
    f = sorted(glob.glob(R + '/' + p))
    return json.load(open(f[-1])) if f else None
print('| input | queries | hubs device | hubs with host copies | ours device | ours whole call | ours failed queries | winner at device scope |\n|---|---|---|---|---|---|---|---|')
for n in ('uniform1m', 'porto1m', 'glove3d', 'gowalla'):
    h = last('hubs_%s_2*.json')
    h = last('hubs_%s_2*.json' % n)
    hd = st.median(h['span_ns'][1:]) / 1e6; hh = st.median(h['hostwall_ns'][1:]) / 1e6
    for tag, lab in ((n, 'rule start'), (n + '_t', 'tuned start')):
        o = last('ours_%s_2*.json' % tag)
        if not o: continue
        fail = max(o['failed'], o['unfinished'] + o['left_active'])
        win = 'ours' if (fail == 0 and o['device_ms'] < hd) else ('hubs' + (' (ours faster but %d failed)' % fail if o['device_ms'] < hd else ''))
        print('| %s, ours %s | %d | %.1f | %.1f | %.1f | %.1f | %d (%.4f %%) | %s |' % (n, lab, h['queries'], hd, hh, o['device_ms'], o['total_ms'], fail, 100.0 * fail / o['queries'], win))
