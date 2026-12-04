"""Warp fullness of the rehosted search's distance test (predictions: model/predictions_occ.md). Design study. GPU 1. Raw on local scratch.

    run.py data                CPU (and one OptiX only launch): point and query files under /dev/shm/occ
    run.py build | s0 | check
    run.py time                launch times: fix 3 with and without the test (same sessions); OptiX of the same process
    run.py clock               fix 2 clock builds with and without the test: loop cycles and cycles inside sessions
    run.py bittu               BITTU on fix 3 (one warp first, then a 128 warp sample of each input)
    run.py analyze"""
import glob, json, os, re, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
RE = os.path.join(ROOT, 'ttu', 'rehost'); S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3'); VENV = os.path.expanduser('~/eoss/.venv/bin/python')
TOP = '/dev/shm/occ'; RAW = '/local/scratch/a/cashman3/raw/occ'
PORTO = '/local/scratch/a/cashman3/thirdparty/pw/data/porto1m.csv'
ENV = dict(os.environ, TTU_GPU='1', RTNN_NO_GAS='1'); ENV.pop('CUDA_VISIBLE_DEVICES', None)
NQ = 65536
INPUTS = ('uni_file', 'uni_morton', 'porto_traj', 'porto_morton')
BUILDS = {'t3': (['--timing', '--fix', '3'], ['--recpts', '--compact']), 't3none': (['--timing', '--fix', '3', '--inline', 'none'], ['--recpts', '--compact']),
          'c2': (['--fix', '2'], ['--recpts']), 'c2none': (['--fix', '2', '--inline', 'none'], ['--recpts'])}


def stamp():
    return time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (time.time_ns() // 1000 % 1000000)


def info():
    return json.load(open(TOP + '/info.json'))


def morton(P):
    lo, hi = P.min(0), P.max(0); q = ((P - lo) / np.where(hi > lo, hi - lo, 1) * 1023).astype(np.uint64)
    code = np.zeros(len(P), np.uint64)
    for b in range(10):
        for a in range(3):
            code |= ((q[:, a] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + a)
    return np.argsort(code, kind='stable')


def save(name, a):
    np.savetxt(os.path.join(TOP, name), a, fmt='%.9g', delimiter=',')


def sample(a):
    """16 groups of 8 consecutive warps (256 queries), evenly spaced over the query order."""
    starts = [i * (len(a) // 16) for i in range(16)]
    return np.concatenate([a[s:s + 256] for s in starts])


def invoke(build, label, extra, tolerate=False, inject=None):
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip(): sys.exit('STOP: GPU not empty')
    cmd = [VENV, RE + '/rtnn_run.py', build, RAW, label] + extra
    env = ENV
    if inject:
        cmd = [VENV, RE + '/run_bittu_rehost.py', build, TOP + '/bittu/bittu.so', inject, label] + extra
        env = dict(ENV, BITTU_RAW=RAW, BITTU_PRINT='2000000000')
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    m = re.search(r'raw file (\S+)', p.stdout)
    ok = m and ('exit 0' in p.stdout or (tolerate and 'exit 4' in p.stdout))
    if not ok: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(m[1]))
    if j.get('ttu_status', 'no error') != 'no error' or j.get('unfinished', 0): sys.exit('STOP status %s %s' % (label, j.get('ttu_status')))
    return j


def opts(inp, warps=8, blocks=NQ // 256, qfile=None):
    i = info()[inp.split('_')[0]]
    return ['--load-pts', i['pts'], '--load-q', qfile or '%s/q_%s.csv' % (TOP, inp), '--r', repr(i['r']), '--warps', str(warps), '--blocks', str(blocks), '--nocpu']


def data():
    os.makedirs(TOP, exist_ok=True)
    # uniform: the C3 points, written by the host itself
    u = TOP + '/pts_uni.csv'
    if not os.path.exists(u):
        invoke(TOP + '/t3_s0', 'dumpuni', ['--mode', 'real', '--stats-only', '--optix-only', '--pts', '65536', '--r', '0.03', '--seed', '9', '--dump-pts', u])
    U = np.loadtxt(u, delimiter=',', dtype=np.float64)
    P = np.loadtxt(PORTO, delimiter=',', dtype=np.float64); s = float((P.max(0) - P.min(0)).max())
    Q = ((P - P.min(0)) / s).astype(np.float32)
    save('pts_porto.csv', Q)
    json.dump(dict(uni=dict(pts=u, r=0.03), porto=dict(pts=TOP + '/pts_porto.csv', r=float(np.float32(3e-5 / s)), scale=s)), open(TOP + '/info.json', 'w'))
    for name, base in (('uni', U[:NQ]), ('porto', Q[:NQ])):
        first = 'file' if name == 'uni' else 'traj'
        for order, a in ((first, base), ('morton', base[morton(base)])):
            save('q_%s_%s.csv' % (name, order), a)
            save('s_%s_%s.csv' % (name, order), sample(a))
            save('w_%s_%s.csv' % (name, order), a[:32])
    print('files written', info())


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + RE, '-o', TOP + '/rtnn_host', RE + '/rtnn_host.cu', '-lcuda'], check=True, env=ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + RE, '-o', TOP + '/rtnn_dev.ptx', RE + '/rtnn_dev.cu'], check=True, env=ENV, capture_output=True)
    import importlib.util
    sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
    t = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(t); t.loader.exec_module(T)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for name, (flags, _) in BUILDS.items():
        for stage in (0, 1):
            out = '%s/%s_s%d' % (TOP, name, stage)
            p = subprocess.run([VENV, RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', out, '--rounds', '1' if stage == 0 else '1000'] + flags, capture_output=True, text=True, env=ENV)
            if p.returncode: sys.exit(p.stdout + p.stderr)
            c = subprocess.run([VENV, S3 + '/check_seq.py', out], capture_output=True, text=True, env=ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
            print(name, 'stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)
    b = subprocess.run(['bash', ROOT + '/bittu/compute/build.sh', TOP + '/bittu'], capture_output=True, text=True, env=dict(ENV, BITTU_EXTRA='-DBITTU_INST=512'))
    if b.returncode: sys.exit(b.stdout[-2000:] + b.stderr[-3000:])
    print('bittu built')


def s0():
    for name, (_, h) in BUILDS.items():
        for inp in INPUTS:
            invoke('%s/%s_s0' % (TOP, name), 's0_%s_%s' % (name, inp), ['--mode', 'inject', '--stats-only'] + h + opts(inp), tolerate=name.endswith('none'))
            print('stage 0', name, inp, 'ok', flush=True)


def check():
    """Smallest first: one warp of each input, then the full set. Full builds must equal OptiX; the no test builds must run the same sessions."""
    for kind, none in (('t3', 't3none'), ('c2', 'c2none')):
        for size in ('w', 'q'):
            for inp in INPUTS:
                kw = dict(warps=1, blocks=1, qfile='%s/w_%s.csv' % (TOP, inp)) if size == 'w' else {}
                a = invoke('%s/%s_s1' % (TOP, kind), 'chk_%s_%s%s' % (kind, size, inp), ['--mode', 'real', '--stats-only'] + BUILDS[kind][1] + opts(inp, **kw))
                b = invoke('%s/%s_s1' % (TOP, none), 'chk_%s_%s%s' % (none, size, inp), ['--mode', 'real', '--stats-only'] + BUILDS[none][1] + opts(inp, **kw), tolerate=True)
                same = [k for k in ('mean_sessions', 'sessions_max', 'lane_efficiency') if a[k] != b[k]]
                print('%s %s %-12s exact vs OptiX (bad %d); neighbours %.1f, sessions mean %.1f max %d, session lane efficiency %.3f; without the test the same sessions: %s' % (kind, size, inp, a['bad_ours_vs_optix'], a['mean_neighbours'], a['mean_sessions'], a['sessions_max'], a['lane_efficiency'], not same), flush=True)
                if a['bad_ours_vs_optix'] or same: sys.exit('STOP')


def timing():
    for rep in range(3):
        for inp in INPUTS:
            for name in ('t3', 't3none'):
                j = invoke('%s/%s_s1' % (TOP, name), 'time_%s_%s_r%d' % (name, inp, rep), ['--mode', 'real', '--stats-only', '--repeat', '7', '--optix-repeat', '11'] + BUILDS[name][1] + opts(inp), tolerate=name == 't3none')
                print('TIME', inp, name, rep, round(st.median(j['ttu_ms'][1:]), 5), round(st.median(j['optix_ms'][1:]), 5), flush=True)


def clock():
    for inp in INPUTS:
        for name in ('c2', 'c2none'):
            j = invoke('%s/%s_s1' % (TOP, name), 'clock_%s_%s' % (name, inp), ['--mode', 'real', '--stats-only', '--repeat', '3'] + BUILDS[name][1] + opts(inp), tolerate=name == 'c2none')
            print('CLOCK', inp, name, 'loop %.0f sessions %.0f' % (j['loop_cycles_mean'], j['session_cycles_mean']), flush=True)


def bittu():
    for inp in INPUTS:
        for tag, kw in (('one', dict(warps=1, blocks=1, qfile='%s/w_%s.csv' % (TOP, inp))), ('sample', dict(warps=8, blocks=16, qfile='%s/s_%s.csv' % (TOP, inp)))):
            rep = '%s/bittu_%s_%s_%s.txt' % (RAW, tag, inp, stamp())
            j = invoke(TOP + '/t3_s1', 'bittu_%s_%s' % (tag, inp), ['--mode', 'real', '--stats-only', '--repeat', '1'] + BUILDS['t3'][1] + opts(inp, **kw), inject=rep)
            n = j['checked']
            inst = int(re.search(r'(\d+) instances', open(rep).read(4000)).group(1))
            print('BITTU', inp, tag, 'exact (bad %d); instances %d, kernel sessions %d' % (j['bad_ours_vs_optix'], inst, round(j['mean_sessions'] * n)), flush=True)
            if j['bad_ours_vs_optix'] or inst != round(j['mean_sessions'] * n): sys.exit('STOP: BITTU count or result differs')


def analyze():
    for inp in INPUTS:
        f = sorted(glob.glob('%s/bittu_sample_%s_2*.txt' % (RAW, inp)))[-1]
        regs, rec = None, {}
        for line in open(f):
            if regs is None and 'result registers:' in line:
                regs = [int(x[1:]) for x in line.split('result registers:')[1].split()]
            if line.startswith('  thread '):
                w = line.split()
                t, k = int(w[1]), int(w[3])
                i = w.index('res')
                res = w[i + 1:w.index('masks')]
                r3, r33 = int(res[regs.index(3)], 16), int(res[regs.index(33)], 16)
                c = (r33 & 0x3f) if (r33 >> 25) == 0x50 and r3 != 0 else 0
                rec.setdefault((t // 32, k), []).append((t % 32, c, int(w[w.index('masks') + 1], 16)))
        warps = sorted({w for w, _ in rec})
        iters = len(rec)
        act = sum(len(v) for v in rec.values())
        S = {key: sum(c for _, c, _ in v) for key, v in rec.items()}
        M = {key: max(c for _, c, _ in v) for key, v in rec.items()}
        L = {key: sum(c > 0 for _, c, _ in v) for key, v in rec.items()}
        tot_s, tot_m = sum(S.values()), sum(M.values())
        within = sum((s + 31) // 32 for s in S.values())
        queue = sum((sum(s for (w2, _), s in S.items() if w2 == w) + 31) // 32 for w in warps)
        runs = [c for v in rec.values() for _, c, _ in v if c]
        # queue drained inside the loop by the lanes still traversing (A of them): drain A entries whenever at least A are pending; the rest after the loop by all 32
        act_q = 0; maxpend_loop = 0; per_warp = []; desc = []
        for w in warps:
            pend = 0; mx = 0
            for k in sorted(k for w2, k in rec if w2 == w):
                A = len(rec[(w, k)]); pend += S[(w, k)]; mx = max(mx, pend)
                while pend >= A: pend -= A; act_q += 1
            act_q += (pend + 31) // 32; maxpend_loop = max(maxpend_loop, mx)
            per_warp.append(sum(S[key] for key in S if key[0] == w))
            desc.append(sum(L[key] for key in L if key[0] == w))
        mask_ok = all(bin(v[0][2]).count('1') == len(v) for v in rec.values())
        print('%-12s warps %d, warp iterations %d (mask agrees with records: %s)' % (inp, len(warps), iters, mask_ok))
        print('   lanes active per session %.1f of 32; lanes with candidates %.1f; candidates per lane run mean %.2f p50 %.0f p99 %.0f max %d' % (act / iters, sum(L.values()) / iters, np.mean(runs), np.median(runs), np.percentile(runs, 99), max(runs)))
        print('   distance test: %.1f candidates per session, %.1f inner iterations; lanes per iteration %.2f of 32 (fullness %.3f)' % (tot_s / iters, tot_m / iters, tot_s / tot_m, tot_s / (32 * tot_m)))
        print('   queue drained by the active lanes only: %d (%.3f of now), most pending at once %d; candidates per warp mean %.0f max %d; runs (descriptors) per warp mean %.0f max %d' % (act_q, act_q / tot_m, maxpend_loop, np.mean(per_warp), max(per_warp), np.mean(desc), max(desc)))
        print('   inner iterations: now %d; shared within a session %d (%.2f of now); per warp queue across sessions %d (%.3f of now)' % (tot_m, within, within / tot_m, queue, queue / tot_m))
    for inp in INPUTS:
        v = {}
        for name in ('t3', 't3none'):
            xs = [st.median(json.load(open(x))['ttu_ms'][1:]) for x in sorted(glob.glob('%s/time_%s_%s_r*_2*.json' % (RAW, name, inp)))]
            v[name] = st.median(xs)
        o = st.median([st.median(json.load(open(x))['optix_ms'][1:]) for x in glob.glob('%s/time_t3_%s_r*_2*.json' % (RAW, inp))])
        c = {n: json.load(open(sorted(glob.glob('%s/clock_%s_%s_2*.json' % (RAW, n, inp)))[-1])) for n in ('c2', 'c2none')}
        full, none = c['c2'], c['c2none']
        print('%-12s launch %.4f ms, without test %.4f ms: test share %.3f | OptiX %.4f | clock build: loop %.0f, in sessions %.0f; without test loop %.0f: share %.3f' % (
            inp, v['t3'], v['t3none'], 1 - v['t3none'] / v['t3'], o, full['loop_cycles_mean'], full['session_cycles_mean'], none['loop_cycles_mean'], 1 - none['loop_cycles_mean'] / full['loop_cycles_mean']))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'build': build, 's0': s0, 'check': check, 'time': timing, 'clock': clock, 'bittu': bittu, 'analyze': analyze}[sys.argv[1]]()
