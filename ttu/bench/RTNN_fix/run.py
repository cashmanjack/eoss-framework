"""Prior mapping changes (predictions: model/priorfix/predictions.md). OptiX programs only. GPU 1, raw under /dev/shm/priorfix.
    run.py bh       RT-BarnesHut breakdown, stock binary, nothing changed: 5 timed runs per size, then one nsys run per size
    run.py rtnn     the three builds of make.py: per config one check run per build, then 5 timed runs per build, builds interleaved
    run.py bhlines  RT-BarnesHut wall time split by when its own output lines arrive"""
import json, os, re, sqlite3, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Base_1'))
os.environ['BASE_GPU'] = '1'
import base_common as B  # noqa: E402
TOP = '/dev/shm/priorfix'
H = B.HOME


def save(name, doc):
    p = '%s/%s_%s.json' % (TOP, name, time.strftime('%Y%m%dT%H%M%S'))
    with open(p, 'x') as f:
        json.dump(doc, f, indent=1)
    print('raw', p)


def bh():
    binp = H + '/OWLRayTracing/build/rtbarneshut'; out = {}
    for name, f in (('g100k', 'bh2_g100k.txt'), ('g1M', 'bh2_g1M.txt')):
        cmd = [binp, 'treelogy', H + '/thirdparty/base_data/' + f]; E = B.env(cuda_visible='0,1')   # the program hard codes CUDA device 1
        runs = [B.run(cmd, H + '/OWLRayTracing/build', E, 600) for _ in range(5)]
        assert all(r['rc'] == 0 for r in runs)
        base = '%s/nsys_%s_%s' % (TOP, name, time.strftime('%H%M%S'))
        B.idle_check()
        p = subprocess.run(['nsys', 'profile', '-o', base, '--stats=false', '-t', 'cuda'] + cmd, cwd=H + '/OWLRayTracing/build', env=E, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
        subprocess.run(['nsys', 'export', '-t', 'sqlite', '-o', base + '.sqlite', base + '.nsys-rep'], check=True, capture_output=True)
        db = sqlite3.connect(base + '.sqlite'); tabs = [r[0] for r in db.execute("select name from sqlite_master where type='table'")]
        tr = {}
        for t in tabs:
            if t.startswith('CUPTI_ACTIVITY_KIND') or t.startswith('OPTIX') or t == 'NVTX_EVENTS':
                cols = [c[1] for c in db.execute('pragma table_info(%s)' % t)]
                if 'start' in cols and 'end' in cols:
                    key = 'nameId' if 'nameId' in cols else ('shortName' if 'shortName' in cols else None)
                    q = 'select %s, count(*), sum(end - start), min(start), max(end) from %s group by 1' % (("(select value from StringIds where id = %s)" % key) if key else "'all'", t)
                    tr[t] = [dict(name=r[0], n=r[1], ms=r[2] / 1e6 if r[2] else 0.0, first_ms=r[3] / 1e6 if r[3] else None, last_ms=r[4] / 1e6 if r[4] else None) for r in db.execute(q)]
        db.close(); os.remove(base + '.sqlite'); os.remove(base + '.nsys-rep')
        printed = {}
        for r in runs:
            for m in re.finditer(r'^([A-Za-z][A-Za-z ]+?)(?: time| Time)?: ([0-9.eE+-]+) seconds', r['stdout'], re.M):
                printed.setdefault(m.group(0).split(':')[0], []).append(float(m.group(2)))
        out[name] = dict(wall_s=[r['wall_s'] for r in runs], printed={k: st.median(v) for k, v in printed.items()}, stdout=runs[0]['stdout'][-4000:], nsys=tr, clock=B.clocks_all(runs))
        print(name, 'wall %.3f s' % st.median(out[name]['wall_s']))
        for k, v in out[name]['printed'].items():
            print('   %-40s %.6f s' % (k, v))
        for t, rows in tr.items():
            big = sorted(rows, key=lambda r: -r['ms'])[:6]
            print('  ', t, ' | '.join('%s x%d %.2f ms' % ((r['name'] or '?')[:40], r['n'], r['ms']) for r in big))
    save('bh', out)


def parse(t):
    p = {}
    for m in re.finditer(r'^\s*time ([^:]+?): ([0-9.eE+-]+) ms', t, re.M):
        k = m.group(1).strip(); p[k] = p.get(k, 0.0) + float(m.group(2))
    k = re.findall(r'KERNEL search (\d+) ms ([0-9.]+)', t)
    p['launches'] = len(k); p['kernel_ms'] = sum(float(x[1]) for x in k); p['queries'] = sum(int(x[0]) for x in k)
    return p


def configs():
    P = json.load(open(H + '/eoss-tethys/model/diag/fair_prep.json'))
    uni = TOP + '/uni1m.csv'
    if not os.path.exists(uni):
        np.savetxt(uni, np.random.default_rng(11).random((1000000, 3)).astype(np.float32), fmt='%.9g', delimiter=',')
    data = dict(u100k=(H + '/thirdparty/div1/data/u100000.csv', {50: 0.05}), uni1m=(uni, {K: P['uni1m']['r99'][str(K)] for K in (5, 50)}),
                porto1m=('/dev/shm/boxcost/porto1m.csv', {K: P['porto1m']['r99'][str(K)] for K in (5, 50)}))
    for name, (f, rs) in data.items():
        for K, r in rs.items():
            for mode, fl in (('p0', ['-p', '0', '-s', '0', '-m', '0', '-d', '0']), ('default', ['-m', '0', '-d', '0'])):
                yield '%s_K%d_%s' % (name, K, mode), ['-f', f, '-r', repr(r), '-k', str(K)] + fl


def rtnn():
    E = B.env(); out = {}
    for cname, args in configs():
        if len(sys.argv) > 2 and not cname.endswith(sys.argv[2]):
            continue
        res = {}
        bins = {b: '/dev/shm/rtnnfix/%s/build/bin/optixNSearch' % b for b in ('base', 'once', 'fast')}
        for b, exe in bins.items():
            B.idle_check()
            p = subprocess.run(['timeout', '-k', '2', '600', exe] + args + ['-c', '1'], cwd=os.path.dirname(exe), env=dict(E, RTNN_CHECK='1'), capture_output=True, text=True)
            m = re.search(r'CHECK (.*)', p.stdout)
            res[b] = dict(rc=p.returncode, check=m.group(1) if m else None, tail=(p.stdout[-1500:] + p.stderr[-800:]) if p.returncode or not m else '', runs=[])
        if any(res[b]['rc'] or not res[b]['check'] for b in res):
            print(cname, 'FAILED', {b: (res[b]['rc'], res[b]['tail'][-300:]) for b in res}, flush=True); out[cname] = res; continue
        for i in range(5):
            for b, exe in bins.items():
                x = B.run([exe] + args, os.path.dirname(exe), E, 600)
                assert x['rc'] == 0, x['stderr']
                res[b]['runs'].append(dict(wall_s=x['wall_s'], full=x['clock']['full_clock'], **parse(x['stdout'])))
        out[cname] = dict(args=args, **res)
        chk = {b: dict(zip(res[b]['check'].split()[::2], res[b]['check'].split()[1::2])) for b in res}
        same = {b: all(chk[b][k] == chk['base'][k] for k in ('queries', 'neighbours', 'full', 'counthash', 'sethash')) for b in res}
        print(cname, 'check same as base:', same, 'outside', [chk[b]['outside'] for b in res], 'full queries', chk['base']['full'], flush=True)
        keys = ('total search time', 'search compute', 'kernel_ms', 'result copy D2H', 'create and upload geometry', 'launches', 'wall_s')
        for b in res:
            print('   %-5s ' % b + ' | '.join('%s %.4g' % (k, st.median([r.get(k, float('nan')) for r in res[b]['runs']])) for k in keys), flush=True)
    save('rtnn', out)


def bhlines():
    """Wall time split by the arrival time of the stock program's own output lines (stdbuf -oL; nothing changed). 5 runs per size."""
    binp = H + '/OWLRayTracing/build/rtbarneshut'; out = {}
    marks = ('Starting run', 'Number of points', 'Bulding', 'Preprocessing Time', 'destroying')
    for name, f in (('g100k', 'bh2_g100k.txt'), ('g1M', 'bh2_g1M.txt')):
        runs = []
        for _ in range(5):
            B.idle_check()
            subprocess.run([B.WARM_BIN, str(B.WARM_MS)], env=B.env(), check=True, capture_output=True)
            t0 = time.perf_counter(); got = {}
            p = subprocess.Popen(['timeout', '-k', '2', '600', 'stdbuf', '-oL', binp, 'treelogy', H + '/thirdparty/base_data/' + f], cwd=H + '/OWLRayTracing/build', env=B.env(cuda_visible='0,1'), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for line in p.stdout:
                for m in marks:
                    if m in line and m not in got: got[m] = time.perf_counter() - t0
            assert p.wait() == 0
            got['exit'] = time.perf_counter() - t0; runs.append(got)
        out[name] = runs
        prev = 0.0
        for m in marks + ('exit',):
            t = st.median([r[m] for r in runs]); print('%-6s up to %-20s %.3f s  (+%.3f)' % (name, m, t, t - prev)); prev = t
    save('bhlines', out)


if __name__ == '__main__':
    os.makedirs(TOP, exist_ok=True)
    dict(bh=bh, bhlines=bhlines, rtnn=rtnn)[sys.argv[1]]()
