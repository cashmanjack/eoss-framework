# Rerun of the four F633 builds, final lists compared with a CPU exact kNN. OptiX only. GPU 1.
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
ROOT = os.path.normpath(os.path.dirname(os.path.abspath(__file__)) + '/../../..'); sys.path.insert(0, ROOT + '/ttu/bench/Base_1')
os.environ['BASE_GPU'] = '1'
import base_common as B
D = '/var/tmp/cashman3_tk/tkdir'; HERE = D; TS = time.strftime('%Y%m%dT%H%M%S')
DT = np.dtype([('ind', '<i4'), ('dist', '<f4'), ('nn', '<i4'), ('pad', '<i4'), ('isect', '<i8')])
DATA = dict(uni1m=('/dev/shm/priorfix/uni1m.csv', '0.001834'), porto1m=('/dev/shm/boxcost/porto1m.csv', '0.000009'))
N = 1000000; TOL = 1e-6
res = []
for name, (path, r0) in DATA.items():
    P = np.loadtxt(path, delimiter=',', dtype=np.float64).astype(np.float32)[:N].astype(np.float64); assert len(P) == N
    T = cKDTree(P)
    for k in (5, 50):
        dd, ii = T.query(P, k + 1, workers=32)
        own = ii == np.arange(N)[:, None]
        drop = np.where(own.any(1), own.argmax(1), k)   # more than k copies of the point: all distances 0, drop any one
        keep = np.ones(dd.shape, bool); keep[np.arange(N), drop] = False
        ex = dd[keep].reshape(N, k); del dd, ii, own, keep
        row = dict(data=name, k=k, r0=r0, input=B.file_info(path), runs={}); exact_all = {}
        for lab, d in (('x', 0), ('y', 1), ('z', 2), ('rand', 3)):
            fb = '%s/ex_%s_%d_%s_%s.bin' % (D, name, k, lab, TS); tf = fb + '.t'
            p = B.run(['%s/bin/tk_d%d' % (D, d), path, str(N), '3', r0, str(k), tf], D, B.env(extra={'TK_FB': fb}), 30)
            open('%s/%s_k%d_%s_%s.log' % (HERE, name, k, lab, TS), 'x').write(p['stdout'] + p['stderr'])
            if p['rc'] != 0 or not os.path.exists(fb): sys.exit('STOP %s %d %s rc %d %s' % (name, k, lab, p['rc'], p['stderr'][-1500:]))
            a = np.fromfile(fb, DT); assert len(a) == N * k
            I = a['ind'].reshape(N, k).astype(np.int64); del a
            os.remove(fb); os.remove(tf)
            valid = (I >= 0).all(1) & (I < N).all(1) & ~(I == np.arange(N)[:, None]).any(1)
            s = np.sort(I, 1); valid &= (s[:, 1:] != s[:, :-1]).all(1)
            got = np.empty((N, k))
            for c in range(k):
                got[:, c] = np.sqrt(((P[np.clip(I[:, c], 0, N - 1)] - P) ** 2).sum(1))
            got.sort(1)
            right = valid & (np.abs(got - ex) <= TOL * ex).all(1)
            strict = valid & (got == ex).all(1)
            assert not (valid & (got < ex * (1 - TOL)).any(1)).any(), 'a list beats the exact answer: reference wrong'
            exact_all[lab] = right
            row['runs'][lab] = dict(right=int(right.sum()), wrong=int((~right).sum()), wrong_strict=int((~strict).sum()), invalid=int((~valid).sum()), wall_s=p['wall_s'])
            print(name, k, lab, json.dumps(row['runs'][lab]), flush=True)
        w = np.stack([~v for v in exact_all.values()])
        row.update(wrong_in_all_four=int(w.all(0).sum()), wrong_in_any=int(w.any(0).sum()))
        print(name, k, 'wrong in all four', row['wrong_in_all_four'], 'in any', row['wrong_in_any'], flush=True)
        res.append(row)
with open('%s/result_%s.json' % (HERE, TS), 'x') as f:
    json.dump(res, f, indent=1)
