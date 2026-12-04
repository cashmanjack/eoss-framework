"""TrueKNN host time, before and after (predictions.md). OptiX and plain CUDA only. usage: python3 run.py BUILDDIR OUT.json (BUILDDIR holds before/b and after/b)."""
import sys, os, re, json, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/../../ttu/bench/Base_1'); import base_common as B
W, OUT = sys.argv[1], sys.argv[2]; D = B.HOME + '/thirdparty/div1/data'
dt = np.dtype([('ind', '<i4'), ('dist', '<f4'), ('nn', '<i4'), ('pad', '<i4'), ('isect', '<i8')])
doc = dict(runs=[], check={})
for n in (100000, 400000):
    data = '%s/u%d.csv' % (D, n)
    cmd = lambda v, t: ['%s/%s/b/sample03-trueknn' % (W, v), data, str(n), '3', '0.004', '16', t]
    for rep in range(5):
        for v in ('before', 'after'):
            t = '%s/out_%s_%d_%d.txt' % (W, v, n, rep)
            x = B.run(cmd(v, t), W, B.env(), 300); os.remove(t); s = x['stdout']
            assert x.get('rc', 0) == 0, x
            host = [dict(zip(('round', 'reset', 'launch', 'rec', 'copy', 'count', 'stop', 'refit'), [int(m[0])] + [float(a) for a in m[1:]]))
                    for m in re.findall(r'HOST (\d+) reset (\S+) launch (\S+) rec (\S+) copy (\S+) count (\S+) stop (\S+) refit (\S+)', s)]
            fc = re.search(r'FINALCOPY (\S+)', s)
            doc['runs'].append(dict(n=n, v=v, rep=rep, host=host, final_copy_ms=float(fc.group(1)) if fc else 0.0,
                loop_ms=1000 * float(re.search(r'True KNN time: (\S+)', s).group(1)), build_ms=1000 * float(re.search(r'Build time: (\S+)', s).group(1)),
                left=[int(a) for a in re.findall(r'points left (\d+)', s)], clock=x.get('clock')))
            print(n, v, rep, doc['runs'][-1]['loop_ms'], flush=True)
    fb = {}
    for v in ('before', 'after'):
        f = '%s/fb_%s_%d.bin' % (W, v, n)
        x = B.run(cmd(v, f + '.t'), W, B.env(extra={'TK_FB': f}), 600); assert x.get('rc', 0) == 0
        fb[v] = np.fromfile(f, dt).reshape(n, 16); os.remove(f); os.remove(f + '.t')
    same = {k: bool(np.array_equal(fb['before'][k], fb['after'][k])) for k in ('ind', 'dist', 'nn', 'isect')}
    p = np.array(open(data).read().replace(',', ' ').split(), np.float64).reshape(-1, 3)[:n].astype(np.float32).astype(np.float64); tree = cKDTree(p)
    q = np.random.default_rng(11).choice(n, 5000, replace=False); d, idx = tree.query(p[q], k=17, workers=-1)
    res = dict(fields_identical=same)
    for v in fb:
        ind = fb[v]['ind'][q].astype(np.int64); ex = 0
        for a, i in enumerate(q):
            other = d[a][idx[a] != i][:16]; row = ind[a]
            if ((row < 0) | (row >= n) | (row == i)).any() or len(set(row.tolist())) != 16: continue
            real = np.sort(np.linalg.norm(p[row] - p[i], axis=1)); ex += bool(np.all(np.abs(real - other) <= 1e-5 * np.maximum(other, 1e-12)))
        res[v + '_exact'] = ex / len(q)
    doc['check'][n] = res; print(n, res, flush=True)
json.dump(doc, open(OUT, 'x'), indent=1)
