"""RTNN settings per cell (predictions model/next3/predictions.md). GPU 1; raw under /dev/shm/rtnnset/raw, one new file per cell.
    run.py go MODE      MODE = knn | radius: per cell and setting one check run (exactness on a sample), then 3 timed runs of the clean build, settings interleaved
    run.py table"""
import glob, json, os, re, statistics as st, subprocess, sys, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
TOP = '/dev/shm/rtnnset'; RAW = TOP + '/raw'; D = '/dev/shm/rtnnset_data'
PREP = json.load(open(ROOT + '/model/diag/fair_prep.json'))
DATA = dict(uni1m=(D + '/uni1m.csv', 'uni1m'), porto1m=('/dev/shm/boxcost/porto1m.csv', 'porto1m'), gowalla=(D + '/gowalla.csv', 'arkR_gowalla'))
SETTINGS = {'p1s2': ['-p', '1', '-s', '2'], 'p0s0': ['-p', '0', '-s', '0'], 'p1s0': ['-p', '1', '-s', '0'], 'p0s2': ['-p', '0', '-s', '2'], 'p1s2a0': ['-p', '1', '-s', '2', '-a', '0']}


def parse(t):
    p = {}
    for m in re.finditer(r'^\s*time ([^:]+?): ([0-9.eE+-]+) ms', t, re.M):
        k = m.group(1).strip(); p[k] = p.get(k, 0.0) + float(m.group(2))
    p['launched'] = [int(x) for x in re.findall(r'Launch (\d+) ', t)]
    return p


class Truth:
    def __init__(self, path):
        self.P = np.loadtxt(path, delimiter=',').astype(np.float32); self.T = cKDTree(self.P.astype(np.float64)); self.cache = {}

    def d2(self, q, r):
        key = (q.tobytes(), r)
        if key not in self.cache:
            i = self.T.query_ball_point(q.astype(np.float64), r * 1.000001)
            x = self.P[i] - q; v = np.sort((x * x).sum(1))
            self.cache[key] = (v[v > 0][:128].astype(np.float64), len(v), int((v > 0).sum()))
        return self.cache[key]


def exact(dump, T, K, r, mode):
    a = np.fromfile(dump, np.float32).reshape(-1, 3 + K); good = 0
    for row in a:
        got = np.sort(row[3:][row[3:] >= 0].astype(np.float64)); t, n_all, n_nz = T.d2(row[:3], r)
        if mode == 'knn':
            want = t[:K]
            good += len(got) == len(want) and np.allclose(got, want, rtol=1e-5, atol=1e-12)
        else:
            good += len(got) in (min(K, n_all), min(K, n_nz)) and bool(np.all(got <= r * r * 1.000001))
    return dict(sampled=len(a), exact=good / len(a))


def go(mode):
    os.makedirs(RAW, exist_ok=True)
    E = B.env()
    for ds, (path, key) in DATA.items():
        T = Truth(path)
        for K in (5, 50, 128):
            r = PREP[key]['r99'][str(K)]; cell = dict(ds=ds, K=K, mode=mode, r=r, settings={})
            base = ['-f', path, '-sm', mode, '-r', repr(r), '-k', str(K), '-m', '0', '-d', '0']
            exe = {n: '%s/%s%d/build/bin/optixNSearch' % (TOP, n, K) for n in ('clean', 'check')}
            for s, fl in SETTINGS.items():
                B.idle_check()
                dump = '%s/dump_%s_%s_%d_%s_%s.f32' % (RAW, mode, ds, K, s, time.strftime('%H%M%S'))
                p = subprocess.run(['timeout', '-k', '2', '600', exe['check']] + base + fl + ['-c', '1'], cwd=os.path.dirname(exe['check']), env=dict(E, RTNN_CHECK='1', RTNN_DUMP=dump), capture_output=True, text=True)
                m = re.search(r'^CHECK (.*)', p.stdout, re.M)
                c = dict(check_rc=p.returncode, check=m.group(1) if m else None, runs=[])
                if m and os.path.exists(dump):
                    c.update(exact(dump, T, K, r, mode)); os.remove(dump)
                if p.returncode:
                    c['tail'] = p.stdout[-3000:] + p.stderr[-1500:]
                cell['settings'][s] = c
            for i in range(3):
                for s, fl in SETTINGS.items():
                    c = cell['settings'][s]
                    if any(x['rc'] for x in c['runs']):
                        continue
                    x = B.run([exe['clean']] + base + fl, os.path.dirname(exe['clean']), E, 600)
                    rec = dict(rc=x['rc'], wall_s=x['wall_s'], full=x['clock']['full_clock'], **parse(x['stdout']))
                    if x['rc']:
                        rec['tail'] = x['stdout'][-3000:] + x['stderr'][-1500:]
                    c['runs'].append(rec)
            with open('%s/cell_%s_%s_%d_%s.json' % (RAW, mode, ds, K, time.strftime('%Y%m%dT%H%M%S')), 'x') as f:
                json.dump(cell, f)
            for s, c in cell['settings'].items():
                ok = [x for x in c['runs'] if not x['rc']]
                msg = ('total %.1f device %.1f ms' % (st.median([x['total search time'] for x in ok]), st.median([x['total search time'] - x.get('result copy D2H', 0) for x in ok]))) if ok else 'FAILED rc %s' % [x['rc'] for x in c['runs']]
                print('%-6s %-8s K %-3d %-7s %s | exact %s (check rc %d)' % (mode, ds, K, s, msg, c.get('exact'), c['check_rc']), flush=True)


def table():
    for mode in ('knn', 'radius'):
        for ds in DATA:
            for K in (5, 50, 128):
                fs = sorted(glob.glob('%s/cell_%s_%s_%d_*.json' % (RAW, mode, ds, K)))
                if not fs:
                    continue
                c = json.load(open(fs[-1])); row = []; dev = {}
                for s in SETTINGS:
                    x = c['settings'][s]; ok = [y for y in x['runs'] if not y['rc']]
                    if len(ok) == 3:
                        v = [y['total search time'] - y.get('result copy D2H', 0) for y in ok]; dev[s] = st.median(v)
                        row.append('%.1f (%.1f%%%s)' % (dev[s], 100 * x.get('exact', float('nan')), '' if all(y['full'] for y in ok) else ' clk'))
                    else:
                        row.append('failed')
                ex = {s: c['settings'][s].get('exact', 0) for s in dev}; top = max(ex.values())
                good = {s: dev[s] for s in dev if ex[s] >= top - 0.002}
                print('| %s | %s | %d | %s | %s | %s |' % (mode, ds, K, ' | '.join(row), min(dev, key=dev.get), min(good, key=good.get)))


if __name__ == '__main__':
    if sys.argv[1] == 'go':
        go(sys.argv[2])
    else:
        table()
