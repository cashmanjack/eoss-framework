"""TrueKNN port (blind tools' recorder build) on Porto: the full set once and the CP-TK calibration sample 3 times, raw output kept, all RND lines parsed.   /usr/bin/python3 tkrounds.py PORTO_CSV"""
import os, re, sys, json, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', '..', '..')
sys.path.insert(0, os.path.join(R, 'ttu', 'bench', 'Base_1')); sys.path.insert(0, os.path.join(R, 'model', 'blind_tools'))
import base_common as B, blind_common as bc
B.WARM_BIN = '/dev/shm/blind_warm'; HOME = os.path.expanduser('~'); BIN = HOME + '/thirdparty/div1/tk/ark/b/sample03-trueknn'
data = sys.argv[1]; r0 = 7.62939e-06; S = '/dev/shm/tkr_%d' % os.getpid(); os.makedirs(S)
_, p32 = bc.read_source(data); pts = p32.astype(np.float64); N = len(pts)
idx = np.sort(np.random.default_rng(21).choice(N, max(5000, int(round(0.02 * N))), replace=False))
lines = [l for l in open(data).read().splitlines() if l.strip()]; sf = S + '/sample.csv'
with open(sf, 'x') as f: f.write('\n'.join(lines[i] for i in idx) + '\n')
def replay(p):
    t = cKDTree(p); n = len(p); a = np.ones(n, bool); r = r0; out = []
    for _ in range(60):
        c = t.query_ball_point(p[a], r, p=np.inf, return_length=True, workers=-1); out.append(float(c.sum()))
        i = np.where(a)[0]; a[i[c - 1 >= 16]] = False
        if not a.any(): break
        r *= 2
    return out
outdir = os.path.join(R, 'notes', 'tkrounds'); ts = time.strftime('%Y%m%dT%H%M%S')
for name, path, n, reps in (('full', data, N, 1), ('sample', sf, len(idx), 3)):
    h = replay(pts if name == 'full' else pts[idx])
    for rep in range(reps):
        x = bc.run_full(B, [BIN, path, str(n), '3', repr(r0), '16', '%s/o%s%d' % (S, name, rep)], os.path.dirname(BIN), B.env(), 3600)
        with open('%s/%s%d_%s.txt' % (outdir, name, rep, ts), 'x') as f: f.write(x['stdout'])
        if x['rc'] != 0: raise SystemExit('rc %d %s' % (x['rc'], x['stderr'][-300:]))
        L = re.findall(r'^RND (\d+) radius (\S+) GT span_ms (\S+) CBK warps \d+ total_warp_cycles \S+ f0_cycles (\S+) f0_calls (\S+)', x['stdout'], re.M)
        old = [l for l in L if re.fullmatch(r'[0-9.]+', l[1])]
        for tag, K in (('all lines', L), ('old parser', old)):
            span = sum(float(l[2]) for l in K); f0 = sum(float(l[3]) for l in K); hits = sum(h[:len(K)])
            print('%s run %d, %s: rounds %d (%s to %s), replay rounds %d, GT sum ms %.4f, f0 cycles per replay box hit (tool formula) %.1f' % (name, rep, tag, len(K), K[0][0], K[-1][0], len(h), span, f0 / hits))
        if rep == 0: print('  radii of rounds 1 to 5:', [l[1] for l in L[:5]], '| GT ms rounds 1 to 4:', [l[2] for l in L[:4]])
import shutil; shutil.rmtree(S)
