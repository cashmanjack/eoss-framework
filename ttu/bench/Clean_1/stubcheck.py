"""POST HOC (no prediction written): real against stub RTNN, clean and probe builds, on the F424 input (u100000, K 50, radius mode). GPU 1, OptiX only.
    /usr/bin/python3 -I stubcheck.py"""
import json, os, re, statistics as st, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'model', 'blind_tools')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import blind_common as bc, base_common as B
H = os.path.expanduser('~/thirdparty')
B.WARM_BIN = '/dev/shm/blind_warm'
builds = {('clean', 'real'): bc.clean_rtnn(50), ('clean', 'stub'): bc.clean_rtnn(50, stub=True),
          ('probe', 'real'): H + '/div1/rtnn/src/build/bin/optixNSearch', ('probe', 'stub'): H + '/div1_stub/rtnn/src/build/bin/optixNSearch'}
out = {}
for r in ('0.05', '0.025'):
    runs = {k: [] for k in builds}
    for i in range(5):
        for k, exe in builds.items():
            B.idle_check()
            x = bc.run_full(B, [exe, '-f', H + '/div1/data/u100000.csv', '-r', r, '-k', '50', '-p', '0', '-s', '0', '-m', '0', '-d', '0'], os.path.dirname(exe), B.env(extra={'RTNN_DRAM_GB': '11.5958'}), 300)
            t = x['stdout'] + x['stderr']; m = re.search(r'KERNEL queries \d+ ms ([\d.]+)', t)
            if x['rc'] or not m: sys.exit('STOP %s' % t[-1500:])
            runs[k].append(float(m[1]))
    v = {k: st.median(x) for k, x in runs.items()}
    out[r] = {'%s %s' % k: runs[k] for k in builds}
    print('r %s | clean real %.4f stub %.4f (stub/real %.2f) | probe real %.4f stub %.4f (stub/real %.2f)' % (r, v[('clean', 'real')], v[('clean', 'stub')], v[('clean', 'stub')] / v[('clean', 'real')], v[('probe', 'real')], v[('probe', 'stub')], v[('probe', 'stub')] / v[('probe', 'real')]), flush=True)
json.dump(out, open('/local/scratch/a/cashman3/raw/clean/stubcheck_%s.json' % time.strftime('%Y%m%dT%H%M%S'), 'x'))
