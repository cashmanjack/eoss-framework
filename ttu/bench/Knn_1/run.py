"""kNN rehost, GATE 1 only (predictions: model/predictions_next4.md section 4): does our loop test exactly the points OptiX hands the heap? GPU 1. Raw on local scratch.
Our traversal loop is the checked one of ttu/rehost, unchanged; --test-r2 FLT_MAX makes its distance test (and the harness OptiX reference's) pass for every record, so
both store every point they are handed. No timing of anything.

    /usr/bin/python3 run.py data | knnlog | build | gate | rounds
"""
import importlib.util, json, os, re, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('adapt', os.path.join(HERE, '..', 'Adapt_1', 'run.py')); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
O = A.O
import stagegate  # noqa: E402  (path set by Adapt_1)
A.TOP = O.TOP = TOP = '/dev/shm/knn1'; A.RAW = O.RAW = RAW = '/local/scratch/a/cashman3/raw/knn1'
HUGE = '3.4028234e38'
DIRX = os.environ.get('KNN_DIRX', '') == '1'   # follow up: our ray and our reference along +x, as the kNN program's
K = 16
SETS = {'uniform': dict(n=262144, q=262144, r0=float(np.float32(0.0125)), cap=512), 'porto': dict(n=1000000, q=65536, r0=float(np.float32(4.29e-6)), cap=4096)}
UNI = ['--pts', '262144', '--r', '0.021', '--seed', '12', '--warps', '8', '--blocks', '1024']
BUILDS = {'%s_c%d' % (v, c): (v, c) for v in ('sched', 'quad') for c in (512, 4096)}
pts_file = lambda n: '%s/pts_%s.csv' % (TOP, n)


def data():
    """As Adapt_1: the host and reference module, the uniform points written by the host (OptiX only launch of a stage 0 build), Porto normalized to the unit cube."""
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + O.RE, '-o', TOP + '/rtnn_host', O.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=O.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', TOP + '/rtnn_dev.ptx', O.RE + '/rtnn_dev.cu'], check=True, env=O.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', TOP + '/rtnn_dev_dirx.ptx', O.RE + '/rtnn_dev.cu', '-DDIRX'], check=True, env=O.ENV, capture_output=True)
    t = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); T = importlib.util.module_from_spec(t); t.loader.exec_module(T)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    A.build_one('boot', 'sched', 64, 0, 1)
    O.invoke(TOP + '/boot', 'dumpuni', ['--mode', 'real', '--stats-only', '--optix-only', '--dump-pts', pts_file('uniform')] + UNI + ['--qpts'])
    S = np.loadtxt(A.DATA + 'porto1m.csv', delimiter=',', dtype=np.float64); s = float((S.max(0) - S.min(0)).max())
    O.save('pts_porto.csv', ((S - S.min(0)) / s).astype(np.float32))
    for n, c in SETS.items():
        with open('%s/q_%s.csv' % (TOP, n), 'w') as f: f.writelines(open(pts_file(n)).readlines()[:c['q']])
        print(n, 'points', sum(1 for _ in open(pts_file(n))), 'queries', c['q'])


def load(n, what):
    return np.loadtxt('%s/%s_%s.csv' % (TOP, what, n), delimiter=',', dtype=np.float64).astype(np.float32)


def knnlog():
    """Our own kNN program (OptiX any hit heap), logging copy: its intersection calls per round. OptiX only."""
    sp2 = importlib.util.spec_from_file_location('ml', os.path.join(HERE, 'make_log.py')); M = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(M)
    d = M.make(TOP + '/knnlog')
    sys.path.insert(0, os.path.join(HERE, '..', 'Base_1')); os.environ['BASE_GPU'] = '1'; import base_common as B
    for n, c in SETS.items():
        B.idle_check()
        env = dict(B.env(), KNNLOG='%s/log_%s' % (TOP, n), KNNLOG_CAP=str(c['cap']))
        p = subprocess.run(['timeout', '-k', '2', '600', d + '/knn_host', pts_file(n), '%s/q_%s.csv' % (TOP, n), str(K), repr(c['r0'])], cwd=d, env=env, capture_output=True, text=True)
        open('%s/knnlog_%s_%s.txt' % (RAW, n, O.stamp()), 'x').write(p.stdout + p.stderr)
        if p.returncode: sys.exit('STOP knn program %s\n%s' % (n, (p.stdout + p.stderr)[-2000:]))
        print(n, ' | '.join(x for x in p.stdout.splitlines() if x.startswith('[Round')), flush=True)


def read_log(n, rd):
    f = '%s/log_%s_r%d.bin' % (TOP, n, rd)
    if not os.path.exists(f): return None
    a = np.fromfile(f, np.uint32); r = a[:1].view(np.float32)[0]; na = int(a[1]); act = a[2:2 + na]; cnt = a[2 + na:2 + 2 * na]; ids = a[2 + 2 * na:]
    assert len(ids) == int(cnt.sum())
    off = np.concatenate([[0], np.cumsum(cnt, dtype=np.int64)])
    return float(r), act, [np.sort(ids[off[i]:off[i + 1]]) for i in range(na)]


def build():
    for name, (v, c) in BUILDS.items():
        A.build_one(name + '_s0', v, c, 0, 1)
        A.build_one(name + 'r5_s0', v, c, 0, 5)
        A.build_one(name + '_s1', v, c, 1, 1000)


def round_args(n, r, qfile, blocks):
    return ['--load-pts', pts_file(n), '--load-q', qfile, '--r', repr(r), '--warps', '8', '--blocks', str(blocks), '--nocpu', '--test-r2', HUGE, '--knn-tree'] + (['--dir-x', '--ptx', 'rtnn_dev_dirx.ptx'] if DIRX else [])


def cases(name):
    v, c = BUILDS[name]
    h = ['--mode', 'inject', '--stats-only'] + A.hopts(v, c)
    out = [(A.binp(name + 'r5', 0), [RAW, 's0r5cap_%s' % name, '--inject-rounds', '5'] + h + A.C1(0.9, 8, 16))]
    out.append((A.binp(name, 0), [RAW, 's0_%s_one' % name] + h + A.SMALL['one']))
    for n, s in SETS.items():
        if s['cap'] != c: continue
        out.append((A.binp(name, 0), [RAW, 's0_%s_%s_r1' % (name, n)] + h + round_args(n, s['r0'], '%s/q_%s.csv' % (TOP, n), min(s['q'] // 256, 4096))))
        out.append((A.binp(name + 'r5', 0), [RAW, 's0_%s_%s_inj' % (name, n), '--inject-rounds', '5'] + h + round_args(n, s['r0'], '%s/q_%s.csv' % (TOP, n), 2)))
    return out


def gate():
    for name in BUILDS:
        k = stagegate.suite(A.binp(name, 1), cases(name), A.WRAP, env=O.ENV)
        print('stage 0', name, 'passed: %d cases, marker written for %s' % (k, stagegate.sha(A.binp(name, 1))[:16]), flush=True)


def read_lists(f, nq):
    a = np.fromfile(f, np.uint32); out = []; i = 0
    for _ in range(nq):
        na = int(a[i]); x = a[i + 1:i + 1 + na]; i += 1 + na; nb = int(a[i]); y = a[i + 1:i + 1 + nb]; i += 1 + nb; out.append((x, y))
    assert i == len(a)
    return out


def differences(lists, ref, q, P, r):
    """Points of ours not in ref (extra) and of ref not in ours (missing), as multisets, and how many of each lie inside the query's box."""
    d = dict(queries=0, extra=0, missing=0, extra_in_box=0, missing_in_box=0)
    r32 = np.float32(r)
    for i, a in enumerate(lists):
        b = ref[i]
        if np.array_equal(a, b): continue
        d['queries'] += 1
        for key, x, y in (('extra', a, b), ('missing', b, a)):
            m = list(x)
            for v in y:
                if v in m: m.remove(v)
            d[key] += len(m); d[key + '_in_box'] += sum(bool((np.abs(P[v] - q[i]) <= r32).all()) for v in m)
    return d


def rounds():
    """Smallest first (one block of round 1), then every round of the program, both builds. Differences are counted, not hidden; the rounds follow the program's active sets."""
    from scipy.spatial import cKDTree
    result = []; TS = O.stamp()
    for n, s in SETS.items():
        P = load(n, 'pts'); Q = load(n, 'q'); tree = cKDTree(P.astype(np.float64))
        for v in ('sched', 'quad'):
            name = '%s_c%d' % (v, s['cap'])
            j = O.invoke(A.binp(name, 1), 'one_%s_%s' % (name, n), ['--mode', 'real', '--stats-only'] + A.hopts(v, s['cap']) + round_args(n, s['r0'], '%s/q_%s.csv' % (TOP, n), 1), tolerate=True)
            if j['capped_queries'] or j['unfinished']: sys.exit('STOP one block %s %s' % (n, v))
            active = np.arange(len(Q), dtype=np.uint32); rd = 0; r = np.float32(s['r0'])
            while read_log(n, rd + 1) is not None:
                rd += 1
                lr, lact, lids = read_log(n, rd)
                if lr != float(r): sys.exit('STOP radius %s round %d' % (n, rd))
                same_active = bool(np.array_equal(lact, active))
                act = lact; nq = len(act); blocks = (nq + 255) // 256
                q = Q[act[np.arange(blocks * 256) % nq]]
                qf = '%s/qr_%s.csv' % (TOP, n); np.savetxt(qf, q, fmt='%.9g', delimiter=',')
                dump = '%s/lists_%s_%s_r%d_%s.bin' % (RAW, v, n, rd, O.stamp())
                j = O.invoke(A.binp(name, 1), 'round_%s_%s_r%d' % (name, n, rd), ['--mode', 'real', '--stats-only', '--dump-lists', dump] + A.hopts(v, s['cap']) + round_args(n, float(r), qf, blocks), tolerate=True)
                if j['unfinished'] or j['capped_queries']: sys.exit('STOP %s %s round %d: unfinished %d capped %d' % (n, v, rd, j['unfinished'], j['capped_queries']))
                lists = read_lists(dump, blocks * 256)[:nq]; os.remove(dump)
                ours = [a for a, _ in lists]
                h = differences(ours, [b for _, b in lists], q, P, r); p = differences(ours, lids, q, P, r); hp = differences([b for _, b in lists], lids, q, P, r)
                cube = tree.query_ball_point(q[:nq].astype(np.float64), float(r), p=np.inf, return_length=True, workers=16)
                cnt = np.array([len(a) for a in ours]); total = int(cnt.sum()); pc = np.array([len(x) for x in lids])
                inbox = [int((np.abs(P[a] - q[i]) <= r).all(1).sum()) for i, a in enumerate(ours)]
                twice = sum(len(np.unique(a)) != len(a) for a in ours)
                done_differs = int(((cnt >= K) != (pc >= K)).sum())
                rec = dict(set=n, build=v, round=rd, radius=float(r), active=nq, active_set_as_program=same_active, points_offered=total, per_query_max=int(cnt.max()), cube_points=int(cube.sum()), over_cube=total / max(int(cube.sum()), 1),
                           queries_missing_an_in_box_point=int((np.array(inbox) < cube).sum()), vs_harness=h, vs_program=p, harness_vs_program=hp, offered_twice_queries=int(twice), done_decision_differs=done_differs, mean_sessions=j['mean_sessions'])
                result.append(rec)
                print('%-7s %-5s round %2d active %6d offered %9d (%.3f of in box) | vs same tree OptiX: %d queries, +%d (-%d) | vs kNN program: %d queries, +%d (-%d) | harness vs program %d queries | in box differences %d | twice %d | done decision differs %d' % (
                    n, v, rd, nq, total, rec['over_cube'], h['queries'], h['extra'], h['missing'], p['queries'], p['extra'], p['missing'], hp['queries'], h['extra_in_box'] + h['missing_in_box'] + p['extra_in_box'] + p['missing_in_box'], twice, done_differs), flush=True)
                active = act[cnt < K]
                r = np.float32(r * np.float32(2.0))
    json.dump(result, open('%s/rounds_%s%s.json' % (RAW, 'dirx_' if DIRX else '', TS), 'x'), indent=1)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'knnlog': knnlog, 'build': build, 'gate': gate, 'rounds': rounds}[sys.argv[1]]()
