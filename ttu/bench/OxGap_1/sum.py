"""sum.py: median of the per process medians (10 warm launches each) of every timed arm in /dev/shm/oxg/raw; every launch's records were checked against OptiX."""
import glob, json, re, statistics as st, collections
R = collections.defaultdict(list)
for f in glob.glob('/dev/shm/oxg/raw/time_t?_*.jsonl'):
    m = re.search(r'time_t\d_(indc?)_(\w+?)_w(\d+)_p(\d)_', f); k, sc, w = m[1], m[2], int(m[3])
    for l in open(f):
        x = json.loads(l); assert not (x.get('wrong') or x.get('unfinished') or x.get('differ'))
        if x['arm'] == 'ox_nat': R[(sc, 'OptiX')].append(x['median_ms'])
        elif x['arm'] == 'nat': R[(sc, '%s w%02d' % (k, w))].append(x['median_ms'])
for k in sorted(R): print('%-12s %-9s %.4f ms (%.4f to %.4f, %d processes)' % (k[0], k[1], st.median(R[k]), min(R[k]), max(R[k]), len(R[k])))
