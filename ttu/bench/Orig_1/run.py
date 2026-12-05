"""run.py small | check | time. The original TrueKNN (build.py). OptiX only, GPU 1, timeout -k 2 30 per process, stop at the first failure.
Raw logs and results: ~/eoss/notes/tethys/trueknn_orig (timestamped, never overwritten). Buffers stay in /dev/shm and are deleted."""
import json, os, re, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + '/../Dir_3')
import importlib.util
sp = importlib.util.spec_from_file_location('dir3', HERE + '/../Dir_3/run.py'); R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
B = R.B
D = '/var/tmp/cashman3_tk/tkorig_build'; OUT = os.path.expanduser('~/eoss/notes/tethys/trueknn_orig'); TS = time.strftime('%Y%m%dT%H%M%S')


def one(build, tag, path, n, r0, k, dump=True):
    fb = '%s/fb_%s_%s.bin' % (D, tag, TS); tf = fb + '.t'
    p = B.run([D + '/bin/' + build, path, str(n), '3', r0, str(k), tf], D, B.env(extra={'NBOUT': fb} if dump else {}), 30)
    with open('%s/%s_%s.log' % (OUT, tag, TS), 'x') as f:
        f.write(p['stdout'] + p['stderr'])
    if p['rc'] != 0 or (dump and not os.path.exists(fb)):
        sys.exit('STOP %s rc %d %s' % (tag, p['rc'], p['stderr'][-1500:]))
    a = None
    if dump:
        a = np.fromfile(fb, R.DT).reshape(n, k); os.remove(fb)
    if os.path.exists(tf):
        os.remove(tf)
    o = p['stdout']
    t = {key: float(re.search(pat, o).group(1)) for key, pat in (('build_s', r'Build time: (\S+) seconds'), ('rounds_s', r'True KNN time: (\S+) seconds'), ('total_s', r'Total time: (\S+)'))}
    t['rounds'] = len(re.findall(r'Round: \d+ Time', o))
    return a, t


def small():
    rng = np.random.default_rng(5)     # F637's small scene: 40 clustered points (hit rays) and 24 isolated (miss rays)
    X = np.vstack([rng.random((40, 3)) * 0.003, 0.1 + rng.random((24, 3)) * 0.9]).astype(np.float32)
    path = '%s/small_%s.csv' % (D, TS); np.savetxt(path, X, fmt='%.9g', delimiter=',')
    P = R.points(path); ex = R.exact(P, 5)
    for build in ('orig', 'fix'):
        a, t = one(build, 'small_' + build, path, len(P), '0.001834', 5)
        right = R.check(P, ex, a['ind'].astype(np.int64))
        print(build, 'wrong of 40 clustered', int((~right[:40]).sum()), 'of 24 isolated', int((~right[40:]).sum()), 'rounds', t['rounds'])
        if build == 'fix' and not right.all():
            sys.exit('STOP: fix wrong on the small scene')


def check():
    res = []
    for name, (path, r0) in R.DATA.items():
        P = R.points(path)
        for k in (5, 50):
            ex = R.exact(P, k)
            for build in ('orig', 'fix'):
                a, t = one(build, 'check_%s_k%d_%s' % (name, k, build), path, len(P), r0, k)
                row = dict(data=name, k=k, build=build, rounds=t['rounds'], wrong=int((~R.check(P, ex, a['ind'].astype(np.int64))).sum()))
                res.append(row); print(json.dumps(row), flush=True)
    with open('%s/check_%s.json' % (OUT, TS), 'x') as f:
        json.dump(res, f, indent=1)


def timing():
    """The program's own timers, one cold run per process, no dump, builds alternated, 5 processes per build."""
    res = []
    for name, (path, r0) in R.DATA.items():
        for k in (5, 50):
            got = {'orig': [], 'fix': []}
            for i in range(5):
                for build in (('orig', 'fix') if i % 2 == 0 else ('fix', 'orig')):
                    got[build].append(one(build, 'time_%s_k%d_%s_p%d' % (name, k, build, i), path, 1000000, r0, k, dump=False)[1])
            for build, v in got.items():
                row = dict(data=name, k=k, build=build, processes=len(v), rounds=sorted({x['rounds'] for x in v}))
                for key in ('build_s', 'rounds_s', 'total_s'):
                    row[key] = float(np.median([x[key] for x in v]))
                row['total_min_max'] = [min(x['total_s'] for x in v), max(x['total_s'] for x in v)]
                res.append(row); print(json.dumps(row), flush=True)
    with open('%s/time_%s.json' % (OUT, TS), 'x') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    dict(small=small, check=check, time=timing)[sys.argv[1]]()
