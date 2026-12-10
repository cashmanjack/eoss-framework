"""sum.py [PREFIX]: median over processes of every (scene, kind, warps per block, arm) in /dev/shm/l1fix/raw/PREFIX*.jsonl (default time_)."""
import glob, json, re, statistics as st, sys
R = {}
for f in glob.glob('/dev/shm/l1fix/raw/%s*.jsonl' % (sys.argv[1] if len(sys.argv) > 1 else 'time_')):
    m = re.search(r'time_(soup|rung)_(\w+?)_w(\d+)_p(\d)_', f)
    for x in map(json.loads, open(f)):
        if x['arm'] == 'stored_reference': assert not x['differ'], f; continue
        assert not x['wrong'] and not x['unfinished'], f
        R.setdefault((m[1], x['arm'], m[2], int(m[3])), []).append(x)
for k in sorted(R):
    v = R[k]
    med = lambda n: st.median(x[n] for x in v)
    parts = ' '.join('%s %.3f' % (n[:-3], med(n)) for n in ('key_ms', 'sort_ms', 'gather_ms', 'trace_ms', 'scatter_ms') if n in v[0])
    print('%-5s %-8s %-6s w%-3d n=%d total %.3f [%.3f to %.3f] ties %d  %s' % (k[0], k[1], k[2], k[3], len(v), med('median_ms'), min(x['median_ms'] for x in v), max(x['median_ms'] for x in v), max(x['ties'] for x in v), parts))
