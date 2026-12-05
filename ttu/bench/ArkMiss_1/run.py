"""Where the Arkade row's missing time is (OptiX only; inputs measured before, not blind).   /usr/bin/python3 run.py PORTO_CSV UNIFORM_TXT
Arkade probe build of the blind tools (float distance), device output. Porto: only the 32 queries of the heaviest warp, and all 10,000. Uniform: the first 32, 1,000, 10,000 protocol queries.
RTNN K 50 (clean build) on 3,200, 50,000 (sampled) and all queries of Porto. Raw json in notes/arkmiss (never overwritten)."""
import os, re, sys, json, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', '..', '..')
sys.path.insert(0, os.path.join(R, 'ttu', 'bench', 'Base_1')); sys.path.insert(0, os.path.join(R, 'model', 'blind_tools'))
import base_common as B, blind_common as bc
HOME = os.path.expanduser('~'); PROBE = HOME + '/thirdparty/blind/ark_probe/sample01-knn'
B.WARM_BIN = '/dev/shm/blind_warm'; S = '/dev/shm/arkmiss_%d' % os.getpid(); os.makedirs(S)
if not os.path.exists(B.WARM_BIN):
    assert bc.sh([HOME + '/opt/cuda-12.8/bin/nvcc', '-O2', '-arch=sm_89', '-o', B.WARM_BIN, os.path.join(R, 'ttu', 'bench', 'Base_1', 'warm.cu')]).returncode == 0
doc = dict(gpu=B.gpu_info(), probe_sha12=bc.sha12(PROBE), ark=[], rtnn=[])
def one(cmd, cwd, extra):
    x = bc.run_full(B, cmd, cwd, B.env(extra=extra), 600); txt = x.pop('stdout'); x['clock'].pop('samples_mhz', None)
    if x['rc'] != 0: raise SystemExit('failed rc %d: %s' % (x['rc'], x['stderr'][-500:]))
    return x, txt
def pick(rx, txt): m = re.search(rx, txt); return float(m.group(1)) if m else None
porto, uni = sys.argv[1], sys.argv[2]
for name, path in (('porto', porto), ('u100000', uni)):
    _, p32 = bc.read_source(path); p2 = p32.astype(np.float64)[:, :2]; N = len(p2); t = cKDTree(p2)
    Q = np.random.default_rng(7).choice(N, 10000, replace=False)
    r = 0.0078125 if name == 'porto' else 0.01708900085567441
    c = t.query_ball_point(p2[Q], r, p=np.inf, return_length=True)
    if name == 'porto': w = int(np.pad(c, (0, -len(c) % 32)).reshape(-1, 32).max(1).argmax()); sets = [('heaviest warp', Q[w * 32:(w + 1) * 32]), ('all 10000', Q)]
    else: sets = [('first 32', Q[:32]), ('first 1000', Q[:1000]), ('all 10000', Q)]
    for label, idx in sets:
        f = '%s/%s_%d.txt' % (S, name, len(idx))
        with open(f, 'x') as g: g.write(''.join('%.9g,%.9g\n' % (a, b) for a, b in np.vstack([p2, p2[idx]])))
        cmd = [PROBE, f, str(N), str(len(idx)), repr(r)]
        for probe in (False, True):
            for rep in range(3):
                x, txt = one(cmd, os.path.dirname(PROBE), {'DEVOUT': '1'} if probe else {'DEVOUT': '1', 'CB_OFF': '1'})
                e = dict(set=name, queries=label, n=len(idx), probe=probe, max_lane_box=int(c.max() if label != 'first 32' and label != 'first 1000' else t.query_ball_point(p2[idx], r, p=np.inf, return_length=True).max()),
                         kernel_ms=pick(r'KERNEL queries \d+ ms (\S+)', txt), f0_cycles=pick(r'f0_cycles (\S+)', txt), f0_calls=pick(r'f0_calls (\S+)', txt), clock=x['clock'], attempts=x['attempts'])
                doc['ark'].append(e)
            v = [e for e in doc['ark'][-3:]]; k = sorted(e['kernel_ms'] for e in v)[1]
            print('ARK %s %s probe=%d max lane %d: kernel ms %.4f (%s) f0_calls %s f0_cycles %s' % (name, label, probe, v[0]['max_lane_box'], k, [e['kernel_ms'] for e in v], v[0]['f0_calls'], v[0]['f0_cycles']), flush=True)
        os.remove(f)
exe = bc.clean_rtnn(50); bc.require_clean(exe); lines = open(porto).read().splitlines(); N = len(lines)
for nq in (3200, 50000, N):
    qf = []
    if nq < N:
        idx = np.sort(np.random.default_rng(11).choice(N, nq, replace=False)); f = '%s/q%d.csv' % (S, nq)
        with open(f, 'x') as g: g.write(''.join(lines[i] + '\n' for i in idx))
        qf = ['-q', f]
    v = []
    for rep in range(3):
        x, txt = one([exe, '-f', porto] + qf + ['-r', '0.00527148912', '-k', '50', '-p', '0', '-s', '0', '-m', '0', '-d', '0'], os.path.dirname(exe), {'RTNN_DRAM_GB': '11.5958'})
        v.append(dict(n=nq, kernel_ms=pick(r'KERNEL queries \d+ ms (\S+)', txt), search_compute_ms=pick(r'time search compute: (\S+) ms', txt), clock=x['clock'], attempts=x['attempts']))
    doc['rtnn'] += v
    print('RTNN %d queries: search compute ms %s | kernel ms %s' % (nq, [e['search_compute_ms'] for e in v], [e['kernel_ms'] for e in v]), flush=True)
import shutil; shutil.rmtree(S)
out = os.path.join(R, 'notes', 'arkmiss', 'arkmiss_%s.json' % time.strftime('%Y%m%dT%H%M%S'))
with open(out, 'x') as f: json.dump(doc, f, indent=1)
print('raw', out)
