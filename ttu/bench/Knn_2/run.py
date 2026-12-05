"""kNN rehost gates 2 and 3 and the breakdown (predictions: model/predictions_knn23.md). GPU 1. Raw on local scratch. Ray +x (gate 1).

    /usr/bin/python3 run.py data | refs | build | gate | exact | time | report
"""
import glob, importlib.util, json, os, re, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['KNN_DIRX'] = '1'
sp = importlib.util.spec_from_file_location('k1', os.path.join(HERE, '..', 'Knn_1', 'run.py')); K1 = importlib.util.module_from_spec(sp); sp.loader.exec_module(K1)
A, O, stagegate = K1.A, K1.O, K1.stagegate
K1.TOP = A.TOP = O.TOP = TOP = '/dev/shm/knn2'; K1.RAW = A.RAW = O.RAW = RAW = '/local/scratch/a/cashman3/raw/knn2'
HUGE, K = K1.HUGE, 16
SETS = {'uniform': dict(n=262144, q=262144, r0=float(np.float32(0.0125)), cap=512), 'porto': dict(n=1000000, q=65536, r0=float(np.float32(4.29e-6)), cap=8192)}
KINDS = ('full', 'dist', 'none')
CAPS = (512, 8192)
WARPS = 4
LANES = 32 * WARPS
pts_file = K1.pts_file


def sets_load(n, what):
    return K1.load(n, what)


def data():
    K1.SETS = SETS
    K1.data()


def mk():
    sp2 = importlib.util.spec_from_file_location('mk', os.path.join(HERE, 'make_knn.py')); M = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(M); return M


def base_env():
    sys.path.insert(0, os.path.join(HERE, '..', 'Base_1')); os.environ['BASE_GPU'] = '1'
    import base_common as B
    return B


def prog(variant, n, extra):
    B = base_env(); B.idle_check(); d = '%s/prog_%s' % (TOP, variant)
    p = subprocess.run(['timeout', '-k', '2', '600', d + '/knn_host', pts_file(n), '%s/q_%s.csv' % (TOP, n), str(K), repr(SETS[n]['r0'])], cwd=d, env=dict(B.env(), **extra), capture_output=True, text=True)
    if p.returncode: sys.exit('STOP program %s %s\n%s' % (variant, n, (p.stdout + p.stderr)[-2000:]))
    return p.stdout


def refs():
    """Build the program variants and record every round's heaps (OptiX only)."""
    M = mk()
    for v in ('full', 'dirz', 'nofresh', 'reg'):
        M.make('%s/prog_%s' % (TOP, v), v)
        for n in SETS:
            out = prog(v, n, {'KNNHEAP': '%s/h_%s_%s' % (TOP, v, n)})
            print(v, n, ' '.join('%s/%s' % m for m in re.findall(r'\[Round (\d+)\] Active=(\d+)', out)), flush=True)


def prog_round(v, n, rd):
    f = '%s/h_%s_%s_r%d.bin' % (TOP, v, n, rd)
    if not os.path.exists(f): return None
    a = np.fromfile(f, np.uint32); r = float(a[:1].view(np.float32)[0]); na = int(a[1]); act = a[2:2 + na].copy()
    h = a[2 + na:].reshape(na, 2 * K)
    return r, act, h[:, 0::2].copy(), h[:, 1::2].copy().view(np.float32)


# ---------------------------------------------------------------- our builds
def hopts(kind, cap):
    return ['--recpts', '--compact', '--cap', str(cap), '--knn', kind, '--test-r2', HUGE, '--dir-x', '--ptx', 'rtnn_dev_dirx.ptx', '--knn-tree', '--nocpu']


def build():
    for kind in KINDS:
        for cap in CAPS:
            for out, stage, rounds in (('%s_c%d_s0' % (kind, cap), 0, 1), ('%s_c%dr5_s0' % (kind, cap), 0, 5), ('%s_c%d_s1' % (kind, cap), 1, 1000)):
                path = '%s/%s' % (TOP, out)
                fl = ['--timing', '--fix', '3', '--sched', '--cap', str(cap), '--knn', 'dist' if kind == 'dist' else 'full'] + (['--inline', 'none'] if kind == 'none' else [])
                p = subprocess.run([O.VENV, O.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', path, '--rounds', str(rounds)] + fl, capture_output=True, text=True, env=O.ENV)
                if p.returncode: sys.exit(p.stdout + p.stderr)
                c = subprocess.run([O.VENV, O.S3 + '/check_seq.py', path], capture_output=True, text=True, env=O.ENV)
                if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (path, c.stdout[-3000:]))
                print(out, 'check_seq ALL PASS', open(path + '.checked').read().strip()[:16], flush=True)


def round_args(n, r, qfile, blocks):
    return ['--load-pts', pts_file(n), '--load-q', qfile, '--r', repr(r), '--warps', str(WARPS), '--blocks', str(blocks)]


def cases(kind, cap):
    h = ['--mode', 'inject', '--stats-only'] + hopts(kind, cap)
    s0, r5 = '%s/%s_c%d_s0' % (TOP, kind, cap), '%s/%s_c%dr5_s0' % (TOP, kind, cap)
    out = [(s0, [RAW, 's0_%s%d_%s' % (kind, cap, k)] + h + a) for k, a in A.SMALL.items() if k != 'cap']
    out += [(r5, [RAW, 's0r5_%s%d_%s' % (kind, cap, k), '--inject-rounds', '5'] + h + a) for k, a in A.SMALL.items() if k != 'cap']
    for n, s in SETS.items():
        if s['cap'] != cap: continue
        out.append((s0, [RAW, 's0_%s%d_%s' % (kind, cap, n)] + h + round_args(n, s['r0'], '%s/q_%s.csv' % (TOP, n), s['q'] // LANES)))
        out.append((r5, [RAW, 's0r5_%s%d_%s' % (kind, cap, n), '--inject-rounds', '5'] + h + round_args(n, s['r0'], '%s/q_%s.csv' % (TOP, n), 4)))
    return out


def gate():
    for kind in KINDS:
        for cap in CAPS:
            s1 = '%s/%s_c%d_s1' % (TOP, kind, cap)
            k = stagegate.suite(s1, cases(kind, cap), A.WRAP, env=O.ENV)
            print('stage 0', kind, cap, 'passed: %d cases, marker for %s' % (k, stagegate.sha(s1)[:16]), flush=True)


def ours_round(n, r, act, Q, kind='full', extra=(), dump=True, label=''):
    s = SETS[n]; blocks = (len(act) + LANES - 1) // LANES
    q = Q[act[np.arange(blocks * LANES) % len(act)]]
    qf = '%s/qr_%s.csv' % (TOP, n); np.savetxt(qf, q, fmt='%.9g', delimiter=',')
    hf = '%s/heap_%s_%s.bin' % (RAW, n, O.stamp())
    j = O.invoke('%s/%s_c%d_s1' % (TOP, kind, s['cap']), 'r_%s_%s%s' % (kind, n, label), ['--mode', 'real', '--stats-only'] + (['--dump-heap', hf] if dump else []) + list(extra) + hopts(kind, s['cap']) + round_args(n, r, qf, blocks), tolerate=True)
    if j['unfinished'] or j['bad_ours_vs_cpu']: sys.exit('STOP %s %s r %g: unfinished %d bad %d' % (n, kind, r, j['unfinished'], j['bad_ours_vs_cpu']))
    if not dump: return j, None
    a = np.fromfile(hf, np.uint32).reshape(-1, 35)[:len(act)]; os.remove(hf)
    return j, (a[:, 0].copy(), a[:, 3:19].copy(), a[:, 19:35].copy().view(np.float32))


def same_answer(id_a, d_a, id_b, d_b):
    """Per query: distances equal within 1e-6 relative, and below the 16th distance the same ids."""
    close = (np.abs(d_a - d_b) <= 1e-6 * np.maximum(np.abs(d_b), 1e-30)).all(1)
    below = d_a < d_a[:, 15:16] * (1 - 1e-6)
    x = np.sort(np.where(below, id_a.astype(np.int64), -1), 1); y = np.sort(np.where(d_b < d_b[:, 15:16] * (1 - 1e-6), id_b.astype(np.int64), -1), 1)
    ids = (x == y).all(1)
    return close, ids


def truth(n, P, Q):
    from scipy.spatial import cKDTree
    t = cKDTree(P.astype(np.float64)); d, i = t.query(Q.astype(np.float64), k=K, workers=-1)
    x = P[i] - Q[:, None, :]; d2 = (x.astype(np.float64) ** 2).sum(2)
    return i, np.sort(d2, 1)


def wrong_vs_truth(d_final, td2):
    """Queries whose 16 distances (squared, float) are not the 16 nearest (relative 1e-5, absolute 1e-15)."""
    d = np.sort(d_final.astype(np.float64), 1)
    return ~(np.abs(d - td2) <= 1e-5 * td2 + 1e-15).all(1)


def exact():
    result = {}; TS = O.stamp()
    for n, s in SETS.items():
        P = sets_load(n, 'pts'); Q = sets_load(n, 'q'); nq = len(Q); res = result[n] = {}
        j, _ = ours_round(n, s['r0'], np.arange(min(LANES, nq), dtype=np.uint32), Q, label='_one')
        print(n, 'one warp block exact against a CPU insert of OptiX candidates', flush=True)
        _, td2 = truth(n, P, Q)
        # rule A: the program's stop rule, compared with the program round by round
        final_i = np.zeros((nq, K), np.uint32); final_d = np.zeros((nq, K), np.float32); active = np.arange(nq, dtype=np.uint32); r = np.float32(s['r0']); rd = 0; rows = []
        while len(active) and rd < 15:
            rd += 1
            pr = prog_round('full', n, rd)
            if pr is None: sys.exit('STOP %s: the program ran fewer rounds' % n)
            if pr[0] != float(r) or not np.array_equal(pr[1], active): sys.exit('STOP %s round %d: radius or active set differs from the program' % (n, rd))
            j, (cnt, ids, d) = ours_round(n, float(r), active, Q, label='_A%d' % rd)
            close, same = same_answer(ids, d, pr[2], pr[3])
            bits = float((d.view(np.uint32) == pr[3].view(np.uint32)).mean())
            row = dict(round=rd, radius=float(r), active=len(active), distances_differ=int((~close).sum()), ids_differ=int((~same).sum()), distance_bits_equal=bits, host_check_bad=j['bad_ours_vs_cpu'], capped_reference=j['capped_queries'])
            rows.append(row)
            print('%-7s rule A round %2d active %6d | vs the program: distances differ in %d queries, ids in %d; bit equal entries %.4f%%' % (n, rd, len(active), row['distances_differ'], row['ids_differ'], 100 * bits), flush=True)
            done = cnt >= K
            final_i[active[done]] = ids[done]; final_d[active[done]] = d[done]
            if rd == 15 or not (~done).any(): final_i[active[~done]] = ids[~done]; final_d[active[~done]] = d[~done]
            active = active[~done]; r = np.float32(r * np.float32(2.0))
        if prog_round('full', n, rd + 1) is not None: sys.exit('STOP %s: the program ran more rounds' % n)
        res['ruleA_rounds'] = rows; res['ours_A_wrong_vs_cpu'] = int(wrong_vs_truth(final_d, td2).sum()); res['queries'] = nq
        # the programs' own final answers
        for v in ('full', 'dirz', 'nofresh', 'reg'):
            fi = np.zeros((nq, K), np.uint32); fd = np.full((nq, K), 3.4028235e38, np.float32); k = 0
            while True:
                pr = prog_round(v, n, k + 1)
                if pr is None: break
                k += 1; fi[pr[1]] = pr[2]; fd[pr[1]] = pr[3]   # a query's last round wins
            res['prog_%s_wrong_vs_cpu' % v] = int(wrong_vs_truth(fd, td2).sum()); res['prog_%s_rounds' % v] = k
            res['prog_%s_answers_differ_from_full' % v] = None
            if v == 'full': full_d, full_i = fd, fi
            else:
                close, same = same_answer(fi, fd, full_i, full_d)
                res['prog_%s_answers_differ_from_full' % v] = int((~(close & same)).sum())
        close, same = same_answer(final_i, final_d, full_i, full_d)
        res['ours_A_final_differs_from_program'] = int((~(close & same)).sum())
        # rule B: stop only when the 16th distance is inside r (then every closer point was offered)
        final_d = np.zeros((nq, K), np.float32); active = np.arange(nq, dtype=np.uint32); r = np.float32(s['r0']); rd = 0
        while len(active):
            rd += 1
            if rd > 30: sys.exit('STOP rule B rounds')
            j, (cnt, ids, d) = ours_round(n, float(r), active, Q, label='_B%d' % rd)
            done = (cnt >= K) & (d[:, 15] <= r * r)
            final_d[active[done]] = d[done]; active = active[~done]; r = np.float32(r * np.float32(2.0))
        res['ours_B_rounds'] = rd; res['ours_B_wrong_vs_cpu'] = int(wrong_vs_truth(final_d, td2).sum())
        print(n, json.dumps({k: v for k, v in res.items() if k != 'ruleA_rounds'}), flush=True)
    json.dump(result, open('%s/exact_%s.json' % (RAW, TS), 'x'), indent=1)


# ---------------------------------------------------------------- timing
def warm():
    w = subprocess.run([TOP + '/warm', '2000'], env=dict(O.ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1'), capture_output=True, text=True, timeout=30)
    if w.returncode: sys.exit('warm failed')


def timing():
    """Rule A rounds. Each round: ours (full, dist, none) in its own process, 9 launches; the program and the register heap program: one process per repetition, every round launched 9 times.
    Warm time of a round = median of launches 2 to 9. 3 repetitions, interleaved, a 2 s warm up process before each process."""
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = []
    for rep in range(3):
        for n, s in SETS.items():
            Q = sets_load(n, 'q')
            for v in ('full', 'reg'):
                warm()
                t = prog(v, n, {'REPEAT': '9'})
                m = re.findall(r'T round (\d+) rep (\d+) active (\d+) ms ([0-9.]+)', t)
                for rd in sorted({int(x[0]) for x in m}):
                    ms = [float(x[3]) for x in m if int(x[0]) == rd]
                    out.append(dict(rep=rep, set=n, what='program' if v == 'full' else 'register heap program', round=rd, active=int([x[2] for x in m if int(x[0]) == rd][0]), first=ms[0], warm=st.median(ms[1:])))
            k = 0
            while True:
                pr = prog_round('full', n, k + 1)
                if pr is None: break
                k += 1
                for kind in KINDS:
                    warm()
                    j, _ = ours_round(n, pr[0], pr[1], Q, kind=kind, extra=['--repeat', '9'], dump=False, label='_t%d_%d' % (rep, k))
                    ms = j['ttu_ms']
                    out.append(dict(rep=rep, set=n, what='ours ' + kind, round=k, active=len(pr[1]), first=ms[0], warm=st.median(ms[1:]), sessions=j['mean_sessions'], lane_efficiency=j['lane_efficiency']))
            for what in ('program', 'register heap program', 'ours full', 'ours dist', 'ours none'):
                v = [x for x in out if x['rep'] == rep and x['set'] == n and x['what'] == what]
                print('TIME rep %d %-7s %-22s rounds %2d  warm sum %.3f ms  first sum %.3f ms' % (rep, n, what, len(v), sum(x['warm'] for x in v), sum(x['first'] for x in v)), flush=True)
    json.dump(out, open('%s/time_%s.json' % (RAW, O.stamp()), 'x'))


def report():
    T = json.load(open(sorted(glob.glob(RAW + '/time_2*.json'))[-1]))
    for n in SETS:
        print('\n%s: search launch time summed over rounds, warm (median of 3 repetitions)' % n)
        tot = {}
        for what in ('program', 'register heap program', 'ours full', 'ours dist', 'ours none'):
            sums = [sum(x['warm'] for x in T if x['rep'] == r and x['set'] == n and x['what'] == what) for r in range(3)]
            first = [sum(x['first'] for x in T if x['rep'] == r and x['set'] == n and x['what'] == what) for r in range(3)]
            tot[what] = st.median(sums)
            print('  %-22s warm %.3f ms (range %.3f to %.3f) | first launches %.3f' % (what, st.median(sums), min(sums), max(sums), st.median(first)))
        print('  program / ours %.2f | register heap program / ours %.2f | program / register heap %.2f' % (tot['program'] / tot['ours full'], tot['register heap program'] / tot['ours full'], tot['program'] / tot['register heap program']))
        print('  parts of ours (differences of builds, not additive with cycle shares): traversal alone %.0f%%, load and distance %.0f%%, heap insert %.0f%%' % (100 * tot['ours none'] / tot['ours full'], 100 * (tot['ours dist'] - tot['ours none']) / tot['ours full'], 100 * (tot['ours full'] - tot['ours dist']) / tot['ours full']))
        print('  per round | active | program | register | ours full | dist | none | sessions/query | lane eff')
        for rd in sorted({x['round'] for x in T if x['set'] == n}):
            g = lambda what, key='warm': st.median(x[key] for x in T if x['set'] == n and x['round'] == rd and x['what'] == what)
            print('  %2d | %6d | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f | %.2f' % (rd, g('ours full', 'active'), g('program'), g('register heap program'), g('ours full'), g('ours dist'), g('ours none'), g('ours full', 'sessions'), g('ours full', 'lane_efficiency')))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'refs': refs, 'build': build, 'gate': gate, 'exact': exact, 'time': timing, 'report': report}[sys.argv[1]]()
