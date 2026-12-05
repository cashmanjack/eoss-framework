"""run.py small | check | time. Straggler finisher (build.py) against the port as is (clean_orig) and fixed (clean_fix). OptiX and plain CUDA only, GPU 1,
timeout -k 2 30 per process, stop at the first failure. Raw (not in git): notes/tethys/strag, timestamped, never overwritten."""
import importlib.util, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('dir3', HERE + '/../Dir_3/run.py'); R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
B = R.B
D = '/var/tmp/cashman3_tk/tkstrag'; OUT = os.path.expanduser('~/eoss/notes/tethys/strag'); TS = time.strftime('%Y%m%dT%H%M%S')
T = (1, 64, 1024)
# version: (binary, TK_STRAG)
V = {'orig': ('/var/tmp/cashman3_tk/tkfix/bin/clean_orig', 0), 'fix': ('/var/tmp/cashman3_tk/tkfix/bin/clean_fix', 0),
     **{'T%d' % t: (D + '/bin/strag', t) for t in T}}


def one(v, tag, path, n, r0, k, reps):
    exe, t = V[v]
    fb = '%s/fb_%s_%s.bin' % (D, tag, TS)
    p = B.run([exe, path, str(n), '3', r0, str(k), fb + '.t'], D, B.env(extra={'TK_FB': fb, 'TK_REP': str(reps), 'TK_STRAG': str(t)}), 30)
    with open('%s/%s_%s.log' % (OUT, tag, TS), 'x') as f:
        f.write(p['stdout'] + p['stderr'])
    if p['rc'] != 0 or not os.path.exists(fb):
        sys.exit('STOP %s rc %d %s' % (tag, p['rc'], p['stderr'][-1500:]))
    a = np.fromfile(fb, R.DT).reshape(n, k); os.remove(fb)
    if os.path.exists(fb + '.t'):
        os.remove(fb + '.t')
    rows = [dict(zip(l.split()[2::2], map(float, l.split()[3::2]))) for l in p['stdout'].splitlines() if l.startswith('REP ') and l.split()[1] != '0']
    assert len(rows) == reps
    return a['ind'].astype(np.int64), rows


def small():
    rng = np.random.default_rng(5)     # F637's small scene: 40 clustered points (hit rays) and 24 isolated (miss rays)
    X = np.vstack([rng.random((40, 3)) * 0.003, 0.1 + rng.random((24, 3)) * 0.9]).astype(np.float32)
    path = '%s/small_%s.csv' % (D, TS); np.savetxt(path, X, fmt='%.9g', delimiter=',')
    P = R.points(path); ex = R.exact(P, 5)
    for v in ('fix', 'T1', 'T64', 'T1024'):
        ind, rows = one(v, 'small_' + v, path, len(P), '0.001834', 5, 2)
        right = R.check(P, ex, ind)
        print(v, 'wrong of 40 clustered', int((~right[:40]).sum()), 'of 24 isolated', int((~right[40:]).sum()), 'rounds', rows[-1]['rounds'], 'finished by brute force', rows[-1].get('strag_n', 0))
        if not right.all():
            sys.exit('STOP: wrong on the small scene')


def check():
    res = []
    for name, (path, r0) in R.DATA.items():
        P = R.points(path)
        for k in (5, 50):
            ex = R.exact(P, k)
            for v in ('fix', 'T1', 'T64', 'T1024'):
                ind, rows = one(v, 'check_%s_k%d_%s' % (name, k, v), path, len(P), r0, k, 1)
                row = dict(data=name, k=k, version=v, wrong=int((~R.check(P, ex, ind)).sum()), **rows[-1])
                res.append(row); print(json.dumps(row), flush=True)
                if row['wrong']:
                    sys.exit('STOP: wrong lists')
    with open('%s/check_%s.json' % (OUT, TS), 'x') as f:
        json.dump(res, f, indent=1)


def timing():
    reps = {('uni1m', 5): 5, ('uni1m', 50): 2, ('porto1m', 5): 2, ('porto1m', 50): 1}     # timed repeats per process, to stay under 30 s (as Dir_3)
    res = []
    for name, (path, r0) in R.DATA.items():
        P = R.points(path)
        for k in (5, 50):
            ex = R.exact(P, k); n = reps[(name, k)]; got = {v: [] for v in V}; wrong = {v: set() for v in V}
            names = list(V)
            for i in range((10 + n - 1) // n):
                for v in names[i % len(names):] + names[:i % len(names)]:
                    ind, rows = one(v, 'time_%s_k%d_%s_p%d' % (name, k, v, i), path, len(P), r0, k, n)
                    got[v] += rows; wrong[v].add(int((~R.check(P, ex, ind)).sum()))
                print('pass', i, name, k, flush=True)
            for v in V:
                row = dict(data=name, k=k, version=v, timed=len(got[v]), wrong=sorted(wrong[v]))
                for key in ('rounds', 'build_ms', 'reset_ms', 'launch_ms', 'total_ms', 'strag_n', 'strag_ms'):
                    if key in got[v][0]:
                        row[key] = float(np.median([x[key] for x in got[v]]))
                row['total_min_max'] = [min(x['total_ms'] for x in got[v]), max(x['total_ms'] for x in got[v])]
                res.append(row); print(json.dumps(row), flush=True)
    with open('%s/time_%s.json' % (OUT, TS), 'x') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    dict(small=small, check=check, time=timing)[sys.argv[1]]()
