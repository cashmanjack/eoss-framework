"""3b tables. /usr/bin/python3 table3b.py"""
import glob, json, statistics as st
R = '/local/scratch/a/cashman3/raw/knn4'
def lastn(p, k):
    return [json.load(open(f)) for f in sorted(glob.glob(R + '/' + p))[-k:]]
print('| set | N | ours auto device ms | ours auto whole call | auto radius ms | brute force ms | brute forced (session limit / round cap) | failures | hubs device | hubs with copies | auto r0 | tuned best (factor, ms) |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
for n in ('uniform1m', 'porto1m', 'glove3d', 'gowalla'):
    o = lastn('ours_%s_auto_2*.json' % n, 3); h = lastn('hubs_%s_2*.json' % n, 3)
    hd = st.median(st.median(x['span_ns'][1:]) for x in h) / 1e6; hh = st.median(st.median(x['hostwall_ns'][1:]) for x in h) / 1e6
    t = [json.load(open(f)) for f in sorted(glob.glob(R + '/ours_%s_[tf]*_brute_2*.json' % n))]
    bt = '-'
    if t:
        b = {}
        for x in t: b.setdefault(x['input'], []).append(x['device_ms'])
        k = min(b, key=lambda i: st.median(b[i])); bt = '%s, %.1f' % (k.split('_')[-1], st.median(b[k]))
    print('| %s | %d | %.1f | %.1f | %.2f | %.2f | %d (%d / %d) | %d | %.1f | %.1f | %.3g | %s |' % (n, o[0]['N'], st.median(x['device_ms'] for x in o), st.median(x['total_ms'] for x in o), st.median(x['auto_ms'] for x in o), st.median(x['brute_ms'] for x in o),
          o[0]['brute_queries'], o[0]['brute_session'], o[0]['brute_round'], max(x['failed'] for x in o), hd, hh, o[0]['auto_r'], bt))
