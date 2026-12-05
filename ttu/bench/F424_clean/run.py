"""F424 rerun with the clean RTNN builds (predictions model/next4/predictions.md). Same input, radii, formula and constants as model/score_4090_batch7b.py; only the measurements change.
The clean folder is only read (hashed before and after). OptiX only. GPU 1, raw under /dev/shm/f424."""
import csv, hashlib, io, json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
H = B.HOME; C = H + '/thirdparty/blind/rtnn_clean_20261204T203117'; TOP = '/dev/shm/f424'
EXE = dict(full=C + '/k50/bin/optixNSearch', stub=C + '/k50_stub/bin/optixNSearch')


def tree_hash():
    h = hashlib.sha256()
    for root, dirs, files in os.walk(C):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f); s = os.stat(p); h.update(('%s %d %d\n' % (p, s.st_size, s.st_mtime_ns)).encode())
    return h.hexdigest()


def main():
    os.makedirs(TOP + '/tmp', exist_ok=True)
    before = tree_hash()
    E = B.env(extra={'RTNN_DRAM_GB': '11.5958', 'TMPDIR': TOP + '/tmp'})
    out = {r: {v: dict(ncu=[], sc=[], ev=[], clk=[]) for v in EXE} for r in ('0.05', '0.025')}
    for i in range(3):
        for r in out:
            for v, exe in EXE.items():
                a = [exe, '-f', H + '/thirdparty/div1/data/u100000.csv', '-r', r, '-k', '50', '-p', '0', '-s', '0', '-m', '0', '-d', '0']
                x = B.run(a, TOP, E, 120); assert x['rc'] == 0, x['stderr']
                out[r][v]['sc'].append(float(re.search(r'time search compute: (\S+)', x['stdout'])[1])); out[r][v]['ev'].append(float(re.search(r'KERNEL queries \d+ ms (\S+)', x['stdout'])[1])); out[r][v]['clk'].append(x['clock']['full_clock'])
                B.idle_check()
                p = subprocess.run(['timeout', '-k', '2', '240', 'ncu', '--csv', '--clock-control', 'none', '--cache-control', 'none', '--metrics', 'gpu__time_duration.sum', '--kernel-name', 'regex:optixLaunch'] + a, cwd=TOP, env=E, capture_output=True, text=True)
                assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-1000:]
                rows = list(csv.DictReader(io.StringIO(p.stdout[p.stdout.find('"ID"'):])))
                k = [float(w['Metric Value'].replace(',', '')) for w in rows if w['Metric Name'] == 'gpu__time_duration.sum' and w['Kernel Name'].startswith('optixLaunch')]
                unit = [w['Metric Unit'] for w in rows if w['Metric Name'] == 'gpu__time_duration.sum'][0]
                out[r][v]['ncu'].append(k[0] / dict(ns=1e6, us=1e3, ms=1.0, nsecond=1e6, usecond=1e3, msecond=1.0)[unit]); out[r][v]['unit'] = unit
    assert tree_hash() == before, 'the clean folder changed'
    SM, CLK, CBREF, N = 128, 2.5e9, 1.01, 100000
    cand = {'0.05': (93.8, 102.2, 0.191, 0.5816, 0.459), '0.025': (13.0, 15.3, 0.058, 0.1148, 0.105)}; res = {}
    for r in out:
        Cn, q, p0, oldKf, oldpred = cand[r]; m = {v: {k: st.median(out[r][v][k]) for k in ('ncu', 'sc', 'ev')} for v in EXE}
        Kf, Ks = m['full']['ncu'], m['stub']['ncu']
        cb = max((Kf - Ks) * 1e-3 * SM * CLK / (1.10 * Cn * N), 0); cq = 4.9 + cb - CBREF; pred = (110 + cq * q) * N / (SM * CLK) * 1e3
        res[r] = dict(full=m['full'], stub=m['stub'], stub_over_full=Ks / Kf, cb=cb, pred=pred, kernel_over_pred=Kf / pred, sc_over_pred=m['full']['sc'] / pred, kernel_over_uncal=Kf / p0)
        print('r %s | full %s | stub %s | stub/full %.2f | cb %.2f | calibrated pred %.4f ms (old %.3f) | kernel/pred %.2f (old %.2f) | search compute/pred %.2f | kernel/uncalibrated %.2f (old %.2f)' % (
            r, {k: round(v, 4) for k, v in m['full'].items()}, {k: round(v, 4) for k, v in m['stub'].items()}, Ks / Kf, cb, pred, oldpred, Kf / pred, oldKf / oldpred, m['full']['sc'] / pred, Kf / p0, oldKf / p0))
    with open('%s/f424_%s.json' % (TOP, time.strftime('%Y%m%dT%H%M%S')), 'x') as f:
        json.dump(dict(raw=out, result=res), f)
    print('all runs at full clock:', all(all(out[r][v]['clk']) for r in out for v in EXE))


if __name__ == '__main__':
    main()
