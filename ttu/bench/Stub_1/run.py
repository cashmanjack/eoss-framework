"""Why the RTNN radius stub is slower than the real build (predictions: model/predictions_blind211.md). OptiX only, GPU 1.
    /usr/bin/python3 run.py DATA K RADIUS NAME      sample of CP-RTNN (seed 11); real, stub and no termination ("cal") builds, 3 runs each, "time search compute" """
import json, os, statistics as st, sys, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); BT = os.path.join(HERE, '..', '..', '..', 'model', 'blind_tools')
sys.path[:0] = [BT, os.path.join(HERE, '..', 'Base_1')]; os.environ['BASE_GPU'] = '1'
import blind_common as bc, base_common as B
data, K, r, name = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
RAW = '/local/scratch/a/cashman3/raw/stub1'; B.WARM_BIN = '/dev/shm/stub1_warm'
bc.sh([os.path.expanduser('~/opt/cuda-12.8/bin/nvcc'), '-O2', '-arch=sm_89', '-o', B.WARM_BIN, os.path.join(HERE, '..', 'Base_1', 'warm.cu')])
comma = '/dev/shm/stub1_%s.csv' % name; pts = bc.to_comma(data, comma).astype(np.float64); N = len(pts)
nq = min(N, max(int(round(0.02 * N)), 50000)); idx = np.sort(np.random.default_rng(11).choice(N, nq, replace=False))
lines = open(comma).read().splitlines(); qf = '/dev/shm/stub1_%s_q.csv' % name; open(qf, 'x').write('\n'.join(lines[i] for i in idx) + '\n')
t = cKDTree(pts); cube = t.query_ball_point(pts[idx], r, p=np.inf, return_length=True, workers=-1).astype(float); sph = t.query_ball_point(pts[idx], r, return_length=True, workers=-1).astype(float)
called = np.where(sph > K, K * (cube + 1) / (sph + 1), cube)
builds = dict(real=bc.clean_rtnn(K), stub=bc.clean_rtnn(K, stub=True), cal=bc.clean_rtnn(K).replace('/k%d/' % K, '/k%d_cal/' % K))
out = dict(data=os.path.basename(data), N=N, nq=nq, K=K, radius=r, mean_box=float(cube.mean()), mean_sphere=float(sph.mean()), mean_called=float(called.mean()), builds={k: bc.require_clean(v) for k, v in builds.items()}, runs={})
try:
    for kind, exe in builds.items():
        rows = []
        for i in range(3):
            x = B.run([exe, '-f', comma, '-q', qf, '-r', repr(r), '-k', str(K), '-p', '0', '-s', '0', '-m', '0', '-d', '0'], os.path.dirname(exe), B.env(extra={'RTNN_DRAM_GB': '11.5958'}), 300)
            if x['rc']: raise SystemExit('STOP %s rc %d %s' % (kind, x['rc'], x['stderr'][-500:]))
            txt = x.pop('stdout'); x['search_ms'] = float(txt.split('time search compute: ')[1].split()[0]); x['clock'].pop('samples_mhz'); rows.append(x)
        out['runs'][kind] = rows
finally:
    os.remove(comma); os.remove(qf)
json.dump(out, open('%s/%s_%s.json' % (RAW, name, time.strftime('%Y%m%dT%H%M%S')), 'x'), indent=1)
m = {k: st.median(x['search_ms'] for x in v) for k, v in out['runs'].items()}
cb = (m['cal'] - m['stub']) * 1e-3 * 142 * 2.5e9 / (nq * 1.10 * cube.mean())
print('%s: %d points, %d queries, K %d, r %.6g | box %.1f sphere %.1f called %.1f' % (name, N, nq, K, r, cube.mean(), sph.mean(), called.mean()))
print('  search ms, median of 3: ' + ', '.join('%s %.4f (%.4f to %.4f, full clock %d of 3)' % (k, m[k], min(x['search_ms'] for x in v), max(x['search_ms'] for x in v), sum(x['clock']['full_clock'] for x in v)) for k, v in out['runs'].items()))
print('  stub over cal %.3f, cal over real %.2f, cost per box candidate (cal minus stub) %.3f cycles' % (m['stub'] / m['cal'], m['cal'] / m['real'], cb))
