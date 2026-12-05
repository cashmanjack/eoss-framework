"""run.py small | classify | time N_PASSES. OptiX only, GPU 1, timeout -k 2 30 per process, stop at the first failure. Builds: Dir_3/build.py.
Raw logs and results go to ~/eoss/notes/tethys/trueknn_fix (timestamped, never overwritten); buffers stay in /dev/shm and are deleted."""
import json, os, re, sys, time
import numpy as np
from scipy.spatial import cKDTree
ROOT = os.path.normpath(os.path.dirname(os.path.abspath(__file__)) + '/../../..'); sys.path.insert(0, ROOT + '/ttu/bench/Base_1')
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
D = '/var/tmp/cashman3_tk/tkfix'; OUT = os.path.expanduser('~/eoss/notes/tethys/trueknn_fix'); TS = time.strftime('%Y%m%dT%H%M%S'); TOL = 1e-6
DT = np.dtype([('ind', '<i4'), ('dist', '<f4'), ('nn', '<i4'), ('pad', '<i4'), ('isect', '<i8')])
DATA = dict(uni1m=('/dev/shm/priorfix/uni1m.csv', '0.001834'), porto1m=('/dev/shm/boxcost/porto1m.csv', '0.000009'))


def exact(P, k):
    dd, ii = cKDTree(P).query(P, k + 1, workers=32)
    own = ii == np.arange(len(P))[:, None]
    keep = np.ones(dd.shape, bool); keep[np.arange(len(P)), np.where(own.any(1), own.argmax(1), k)] = False
    return dd[keep].reshape(len(P), k)


def check(P, ex, I):
    N, k = I.shape
    valid = (I >= 0).all(1) & (I < N).all(1) & ~(I == np.arange(N)[:, None]).any(1)
    s = np.sort(I, 1); valid &= (s[:, 1:] != s[:, :-1]).all(1)
    got = np.empty((N, k))
    for c in range(k):
        got[:, c] = np.sqrt(((P[np.clip(I[:, c], 0, N - 1)] - P) ** 2).sum(1))
    got.sort(1)
    return valid & (np.abs(got - ex) <= TOL * ex).all(1)


def one(build, tag, path, n, r0, k, extra):
    fb = '%s/fb_%s_%s.bin' % (D, tag, TS); e = dict(extra, TK_FB=fb)
    p = B.run([D + '/bin/' + build, path, str(n), '3', r0, str(k), fb + '.t'], D, B.env(extra=e), 30)
    with open('%s/%s_%s.log' % (OUT, tag, TS), 'x') as f:
        f.write(p['stdout'] + p['stderr'])
    if p['rc'] != 0 or not os.path.exists(fb):
        sys.exit('STOP %s rc %d %s' % (tag, p['rc'], p['stderr'][-1500:]))
    a = np.fromfile(fb, DT).reshape(n, k); os.remove(fb)
    if os.path.exists(fb + '.t'):
        os.remove(fb + '.t')
    return a, p


def points(path):
    return np.loadtxt(path, delimiter=',', dtype=np.float64).astype(np.float32).astype(np.float64)


def small():
    # 40 clustered points (their rays are offered neighbors at once: hits) and 24 isolated points (nothing but themselves in round 1: misses)
    rng = np.random.default_rng(5)
    X = np.vstack([rng.random((40, 3)) * 0.003, 0.1 + rng.random((24, 3)) * 0.9]).astype(np.float32)
    path = '%s/small_%s.csv' % (D, TS); np.savetxt(path, X, fmt='%.9g', delimiter=',')
    P = points(path); ex = exact(P, 5); res = {}
    for build in ('probe_orig', 'probe_fix', 'clean_orig', 'clean_fix'):
        for mode in ({}, {'TK_REP': '2'}):
            a, p = one(build, 'small_%s_rep%d' % (build, bool(mode)), path, len(P), '0.001834', 5, mode)
            right = check(P, ex, a['ind'].astype(np.int64))
            res[build + ('_rep' if mode else '')] = [int((~right[:40]).sum()), int((~right[40:]).sum())]
    print('wrong [of 40 clustered, of 24 isolated]', res)
    if any(res[x] != [0, 0] for x in res if 'fix' in x):
        sys.exit('STOP: fix wrong on the small scene')


def classify():
    res = []
    for name, (path, r0) in DATA.items():
        P = points(path)
        for k in (5, 50):
            ex = exact(P, k)
            for build in ('probe_orig', 'probe_fix'):
                st = '%s/stop_%s_k%d_%s_%s.bin' % (D, name, k, build, TS)
                a, p = one(build, '%s_k%d_%s' % (name, k, build), path, len(P), r0, k, {'TK_STOP': st})
                rq = np.fromfile(st, np.uint8); os.remove(st); assert len(rq) == len(P) and rq.min() >= 1
                R = np.float32(r0) * np.exp2(rq.astype(np.float32) - 1)
                right = check(P, ex, a['ind'].astype(np.int64)); beyond = a['dist'][:, k - 1] > R
                row = dict(data=name, k=k, build=build, rounds=int(rq.max()), wrong=int((~right).sum()), wrong_kth_beyond_radius=int((~right & beyond).sum()),
                           wrong_kth_within_radius=int((~right & ~beyond).sum()), right_kth_beyond_radius=int((right & beyond).sum()),
                           wrong_true_kth_beyond_radius=int((~right & (ex[:, k - 1] > R)).sum()))
                res.append(row); print(json.dumps(row), flush=True)
    with open('%s/classify_%s.json' % (OUT, TS), 'x') as f:
        json.dump(res, f, indent=1)


def timing():
    reps = {('uni1m', 5): 5, ('uni1m', 50): 2, ('porto1m', 5): 2, ('porto1m', 50): 1}     # timed repeats per process, to stay under 30 s
    res = []
    for name, (path, r0) in DATA.items():
        P = points(path)
        for k in (5, 50):
            ex = exact(P, k); n = reps[(name, k)]; got = {'clean_orig': [], 'clean_fix': []}; wrong = {x: [] for x in got}
            for i in range((10 + n - 1) // n):
                for build in (('clean_orig', 'clean_fix') if i % 2 == 0 else ('clean_fix', 'clean_orig')):
                    a, p = one(build, 'time_%s_k%d_%s_p%d' % (name, k, build, i), path, len(P), r0, k, {'TK_REP': str(n)})
                    rows = [dict(zip(l.split()[2::2], map(float, l.split()[3::2]))) for l in p['stdout'].splitlines() if l.startswith('REP ') and l.split()[1] != '0']
                    assert len(rows) == n
                    got[build] += rows; wrong[build].append(int((~check(P, ex, a['ind'].astype(np.int64))).sum()))
            for build in got:
                row = dict(data=name, k=k, build=build, timed=len(got[build]), processes=len(wrong[build]), wrong_per_process=sorted(set(wrong[build])))
                for key in ('rounds', 'build_ms', 'reset_ms', 'launch_ms', 'total_ms'):
                    v = [x[key] for x in got[build]]; row[key] = float(np.median(v))
                    if key == 'total_ms':
                        row['total_min_max'] = [min(v), max(v)]
                res.append(row); print(json.dumps(row), flush=True)
    with open('%s/time_%s.json' % (OUT, TS), 'x') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    dict(small=small, classify=classify, time=timing)[sys.argv[1]]()
