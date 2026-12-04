"""Full exactness, per launch kernel choice and RTNN's query order (predictions: model/predictions_adapt.md). GPU 1. Raw on local scratch.

    /usr/bin/python3 run.py data      radii, point and query files, neighbor count maxima, the selector's choice (CPU; one OptiX only launch for the uniform points)
    /usr/bin/python3 run.py order     RTNN's own query order, read from its query dump (OptiX program, no traversal unit code of ours)
    ... run.py build | gate | exact | time | rtnn
"""
import importlib.util, json, os, re, shutil, statistics as st, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sp = importlib.util.spec_from_file_location('occ', os.path.join(HERE, '..', 'Occ_1', 'run.py')); O = importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
for p in (os.path.join(ROOT, 'ttu', 'rehost'), os.path.join(ROOT, 'ttu', 'config')):
    sys.path.insert(0, p)
import choose, stagegate  # noqa: E402
O.TOP = TOP = '/dev/shm/adapt'; O.RAW = RAW = '/local/scratch/a/cashman3/raw/adapt'
WRAP = os.path.join(O.RE, 'rtnn_run.py')
RTNN = os.path.expanduser('~/thirdparty/div1/rtnn/src/build/bin/optixNSearch')
DATA = '/local/scratch/a/cashman3/thirdparty/pw/data/'
SOURCES = {'porto': DATA + 'porto1m.csv', 'gowalla': DATA + 'arkRc_gowalla.csv', 'glove': DATA + 'arkRc_glove3d.csv'}
SETS = ('uniform', 'porto', 'gowalla', 'glove')
ORDERS = ('file', 'rsort')
UNI = ['--pts', '262144', '--r', '0.021', '--seed', '12', '--warps', '8', '--blocks', '1024']
C1 = lambda r, w, b, q=True: ['--pts', '4096', '--r', str(r), '--seed', '7', '--warps', str(w), '--blocks', str(b)] + (['--qpts'] if q else [])
SMALL = {'one': C1(0.08, 1, 1), 'miss': C1(0.0005, 8, 16, False), 'c1': C1(0.08, 8, 16), 'cap': C1(0.3, 8, 16)}
BASE = ('sched', 'quad')


def info():
    return json.load(open(TOP + '/info.json'))


def args(name, order):
    """Host options of one input: data set and query order."""
    if name == 'uniform':
        return UNI + (['--qpts'] if order == 'file' else ['--load-q', TOP + '/q_uniform_rsort.csv'])
    i = info()[name]
    return ['--load-pts', i['pts'], '--load-q', '%s/q_%s_%s.csv' % (TOP, name, order), '--r', repr(i['r']), '--warps', '8', '--blocks', '256', '--nocpu']


def caps():
    return {n: i['cap'] for n, i in info().items()}


def builds():
    """name -> (variant, cap)."""
    c = sorted({v for v in caps().values() if v > 64})
    return dict([(v, (v, 64)) for v in BASE] + [('%s_c%d' % (v, k), (v, k)) for v in BASE for k in c])


def hopts(variant, cap):
    return ['--recpts', '--compact'] + (['--quad'] if variant == 'quad' else []) + (['--cap', str(cap)] if cap != 64 else [])


def build_name(variant, name):
    return variant if caps()[name] == 64 else '%s_c%d' % (variant, caps()[name])


def binp(name, stage):
    return '%s/%s_s%d' % (TOP, name, stage)


def data():
    from scipy.spatial import cKDTree
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    env = dict(O.ENV)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + O.RE, '-o', TOP + '/rtnn_host', O.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=env, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', TOP + '/rtnn_dev.ptx', O.RE + '/rtnn_dev.cu'], check=True, env=env, capture_output=True)
    t = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); T = importlib.util.module_from_spec(t); t.loader.exec_module(T)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    # the uniform points, written by the host itself (OptiX only launch of a stage 0 build: no traversal unit code)
    build_one('boot', 'sched', 64, 0, 1)
    u = TOP + '/pts_uniform.csv'
    if not os.path.exists(u):
        O.invoke(TOP + '/boot', 'dumpuni', ['--mode', 'real', '--stats-only', '--optix-only', '--dump-pts', u] + UNI + ['--qpts'])
    inf = {}
    for name in SETS:
        if name == 'uniform':
            P = np.loadtxt(u, delimiter=None if ',' not in open(u).readline() else ',', dtype=np.float64).astype(np.float32); Q = P; r = float(np.float32(0.021)); pts = u
        else:
            S = np.loadtxt(SOURCES[name], delimiter=',', dtype=np.float64); s = float((S.max(0) - S.min(0)).max())
            P = ((S - S.min(0)) / s).astype(np.float32); pts = '%s/pts_%s.csv' % (TOP, name)
            O.save('pts_%s.csv' % name, P)
            Q = P[:O.NQ]; O.save('q_%s_file.csv' % name, Q)
        tree = cKDTree(P.astype(np.float64))
        count = lambda q, rr: tree.query_ball_point(q.astype(np.float64), rr, return_length=True, workers=16)
        if name == 'porto':
            r = float(np.float32(3e-5 / s))
        elif name != 'uniform':   # mean count within r over every 16th query = 15, by bisection
            lo, hi = 1e-8, 1.0
            for _ in range(60):
                mid = (lo * hi) ** 0.5
                lo, hi = (mid, hi) if count(Q[::16], mid).mean() < 15 else (lo, mid)
            r = float(np.float32(hi))
        n = count(Q, r); mx = int(n.max())
        cap = 64 if mx <= 64 else (mx + 16 + 255) // 256 * 256
        pick = choose.choose(P, Q, r)
        inf[name] = dict(pts=pts, r=r, n=len(P), q=len(Q), mean=float(n.mean()), max=mx, over64=int((n > 64).sum()), cap=cap, pick=pick)
        print(name, json.dumps(inf[name]), flush=True)
    json.dump(inf, open(TOP + '/info.json', 'w'), indent=1)
    json.dump(inf, open('%s/info_%s.json' % (RAW, O.stamp()), 'x'), indent=1)


def rtnn_env():
    sys.path.insert(0, os.path.join(ROOT, 'model', 'blind_tools')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Base_1'))
    os.environ['BASE_GPU'] = '1'
    import blind_common as bc, base_common as B
    return bc, B, B.env(extra={'RTNN_DRAM_GB': '11.5958'})


def rtnn_cmd(name, qfile, k):
    i = info()[name]
    return [RTNN, '-f', i['pts'], '-q', qfile, '-r', repr(i['r']), '-k', str(k), '-p', '0', '-s', '0', '-m', '0', '-d', '0']


def qfile(name):
    return info()[name]['pts'] if name == 'uniform' else '%s/q_%s_file.csv' % (TOP, name)


def order():
    bc, B, env = rtnn_env()
    for name in SETS:
        Q = np.loadtxt(qfile(name), delimiter=',', dtype=np.float64).astype(np.float32)
        d = tempfile.mkdtemp(prefix='adapt_dump_', dir='/dev/shm'); p = None
        B.idle_check()
        try:   # the process is ours: stopped through its own handle once the launch order file is complete
            p = subprocess.Popen(rtnn_cmd(name, qfile(name), 50), cwd=os.path.dirname(RTNN), env=dict(env, RTNN_DUMP=d), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            f = d + '/rays0.bin'; t0 = time.time()
            while time.time() - t0 < 300 and p.poll() is None and not (os.path.exists(f) and os.path.getsize(f) >= len(Q) * 32):
                time.sleep(0.2)
            time.sleep(0.5); p.kill(); p.wait()
            R = np.fromfile(f, np.float32).reshape(-1, 8)[:, :3]
        finally:
            if p is not None and p.poll() is None: p.kill(); p.wait()
            shutil.rmtree(d, ignore_errors=True)
        key = lambda a: a[np.lexsort(a.T[::-1])]
        if len(R) != len(Q) or not np.array_equal(key(R), key(Q)): sys.exit('STOP: RTNN dump of %s is not a permutation of our queries (%d, %d)' % (name, len(R), len(Q)))
        O.save('q_%s_rsort.csv' % name, R)
        moved = float((R != Q).any(1).mean())
        print('%-8s RTNN launch order read: %d queries, a permutation of ours; %.1f%% of positions differ from file order' % (name, len(R), 100 * moved), flush=True)


def build_one(out, variant, cap, stage, rounds):
    fl = ['--timing', '--fix', '3', '--sched'] + (['--quad'] if variant == 'quad' else []) + (['--cap', str(cap)] if cap != 64 else [])
    path = '%s/%s' % (TOP, out)
    p = subprocess.run([O.VENV, O.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', path, '--rounds', str(rounds)] + fl, capture_output=True, text=True, env=O.ENV)
    if p.returncode: sys.exit(p.stdout + p.stderr)
    c = subprocess.run([O.VENV, O.S3 + '/check_seq.py', path], capture_output=True, text=True, env=O.ENV)
    if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (path, c.stdout[-3000:]))
    print(out, 'stage', stage, 'check_seq ALL PASS', open(path + '.checked').read().strip()[:16], flush=True)


def build():
    for name, (variant, cap) in builds().items():
        build_one(name + '_s0', variant, cap, 0, 1)
        build_one(name + 'r5_s0', variant, cap, 0, 5)
        build_one(name + '_s1', variant, cap, 1, 1000)


def cases(name):
    variant, cap = builds()[name]
    h = ['--mode', 'inject', '--stats-only'] + hopts(variant, cap)
    s0, r5 = binp(name, 0), binp(name + 'r5', 0)
    out = []
    mine = [n for n in SETS if build_name(variant, n) == name]
    if cap == 64:
        for k, a in SMALL.items():
            out.append((s0, [RAW, 's0_%s_%s' % (name, k)] + h + a))
            out.append((r5, [RAW, 's0r5_%s_%s' % (name, k), '--inject-rounds', '5'] + h + a))
        for rr in ('0.5', '0.9'):
            out.append((r5, [RAW, 's0r5cap_%s_%s' % (name, rr), '--inject-rounds', '5'] + h + C1(rr, 8, 16)))
    else:
        out.append((r5, [RAW, 's0r5cap_%s' % name, '--inject-rounds', '5'] + h + C1(0.9, 8, 16)))
    for n in mine:
        for o in ORDERS:
            out.append((s0, [RAW, 's0_%s_%s_%s' % (name, n, o)] + h + args(n, o)))
    return out


def gate():
    for name in builds():
        n = stagegate.suite(binp(name, 1), cases(name), WRAP, env=O.ENV)
        print('stage 0', name, 'passed: %d cases, marker written for %s' % (n, stagegate.sha(binp(name, 1))[:16]), flush=True)


def exact():
    """Smallest first. Every neighbor of every query: the build with the cap above the largest count, both variants, both orders, against OptiX (uniform also CPU)."""
    for name, (variant, cap) in builds().items():
        if cap == 64:
            for k, a in SMALL.items():
                j = O.invoke(binp(name, 1), 'chk_%s_%s' % (name, k), ['--mode', 'real', '--stats-only'] + hopts(variant, cap) + a)
                if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu']: sys.exit('STOP wrong %s %s %s' % (name, k, j))
            print('small cases', name, 'exact', flush=True)
        else:   # a cap build: one warp first
            j = O.invoke(binp(name, 1), 'chk_%s_one' % name, ['--mode', 'real', '--stats-only'] + hopts(variant, cap) + SMALL['one'])
            if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu']: sys.exit('STOP wrong %s %s' % (name, j))
            print('one warp', name, 'exact', flush=True)
    for n in SETS:
        got = {}
        for o in ORDERS:
            for v in BASE:
                name = build_name(v, n)
                j = O.invoke(binp(name, 1), 'full_%s_%s_%s' % (name, n, o), ['--mode', 'real', '--stats-only'] + hopts(v, caps()[n]) + args(n, o))
                if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['capped_queries'] or j['unfinished']: sys.exit('STOP %s %s %s %s' % (n, o, v, j))
                got[(o, v)] = j
                print('FULL %-8s %-5s %-5s exact: %d queries, all neighbors compared (cap %d >= max %d); mean %.2f, sessions %.2f' % (n, o, v, j['checked'], j['cap'], j['max_neighbours'], j['mean_neighbours'], j['mean_sessions']), flush=True)
        if len({(g['mean_neighbours'], g['max_neighbours']) for g in got.values()}) != 1: sys.exit('STOP: counts differ between orders or builds')


def timing():
    for rep in range(3):
        for n in SETS:
            for o in ORDERS:
                for v in BASE:
                    j = O.invoke(binp(v, 1), 'time_%s_%s_%s_r%d' % (v, n, o, rep), ['--mode', 'real', '--stats-only', '--repeat', '7', '--optix-repeat', '11'] + hopts(v, 64) + args(n, o))
                    if j['bad_ours_vs_optix']: sys.exit('STOP wrong')
                    print('TIME %-8s %-5s %-5s %d %.5f harness_optix %.5f' % (n, o, v, rep, st.median(j['ttu_ms'][1:]), st.median(j['optix_ms'][1:])), flush=True)


def timecap():
    """The chosen build with every neighbor stored (the cap build), RTNN's query order: the like for like partner of RTNN without a cap."""
    for rep in range(3):
        for n in SETS:
            v = info()[n]['pick']['build']
            if caps()[n] == 64: continue
            j = O.invoke(binp(build_name(v, n), 1), 'timecap_%s_%s_r%d' % (n, v, rep), ['--mode', 'real', '--stats-only', '--repeat', '7'] + hopts(v, caps()[n]) + args(n, 'rsort'))
            if j['bad_ours_vs_optix'] or j['capped_queries']: sys.exit('STOP wrong')
            print('TIMECAP %-8s %-5s %d %.5f' % (n, v, rep, st.median(j['ttu_ms'][1:])), flush=True)


def rtnn():
    bc, B, env = rtnn_env()
    B.WARM_BIN = TOP + '/warm'
    if not os.path.exists(B.WARM_BIN):
        subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', B.WARM_BIN, os.path.join(ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = {}
    for n in SETS:
        i = info()[n]
        load = lambda f: np.loadtxt(f, delimiter=',', dtype=np.float64).astype(np.float32)
        B.idle_check()
        print(n, 'load check', bc.load_check(rtnn_cmd(n, qfile(n), 50), os.path.dirname(RTNN), env, load(i['pts']), load(qfile(n))), flush=True)
        big = max(i['max'] + 16, 64)
        for k in (50, big):
            runs = []
            for _ in range(5):
                x = bc.run_full(B, rtnn_cmd(n, qfile(n), k), os.path.dirname(RTNN), env, 300)
                txt = x.pop('stdout') + x['stderr']
                m = re.search(r'time search compute: ([0-9.eE+-]+) ms', txt); kr = re.search(r'KERNEL queries \d+ ms ([0-9.]+)', txt)
                if x['rc'] or not m or not kr: sys.exit('STOP rtnn %s' % txt[-2000:])
                runs.append(dict(search_ms=float(m[1]), kernel_ms=float(kr[1]), full_clock=x['clock']['full_clock']))
            used = [y for y in runs if y['full_clock']]
            out['%s | K %d' % (n, k)] = runs
            print('RTNN %-8s K %-6d launch event %.4f ms (%d of 5 runs at full clock)' % (n, k, st.median([y['kernel_ms'] for y in used]) if used else float('nan'), len(used)), flush=True)
    json.dump(out, open('%s/rtnn_%s.json' % (RAW, O.stamp()), 'x'))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'order': order, 'build': build, 'gate': gate, 'exact': exact, 'time': timing, 'timecap': timecap, 'rtnn': rtnn}[sys.argv[1]]()
