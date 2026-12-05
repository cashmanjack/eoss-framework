"""kNN made exact and timed end to end (predictions: model/predictions_knn_exact.md). GPU 1. Raw on local scratch, timestamped, never overwritten. Ray +x.

    /usr/bin/python3 run.py data | written | build | gate | variants | first | time | report | bits
Inputs: uniform 262,144 (queries = points) and Porto 1M with its first 65,536 points as queries. K 16."""
import glob, importlib.util, json, os, re, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['KNN_DIRX'] = '1'; os.environ['RTNN_NO_GAS'] = '1'


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


K1 = load_mod('k1', os.path.join(HERE, '..', 'Knn_1', 'run.py'))
A, O, stagegate = K1.A, K1.O, K1.stagegate
M = load_mod('mk', os.path.join(HERE, 'make.py'))
K1.TOP = A.TOP = O.TOP = TOP = '/dev/shm/knnx'; K1.RAW = A.RAW = O.RAW = RAW = '/local/scratch/a/cashman3/raw/knnx'
HUGE, K, LANES = K1.HUGE, 16, 128
SETS = {'uniform': dict(n=262144, q=262144, r0=float(np.float32(0.0125)), cap=512), 'porto': dict(n=1000000, q=65536, r0=float(np.float32(4.29e-6)), cap=8192)}
CAPS = (64, 512)   # 64: the end to end build (68 word out records); 512: the base (the stride of the F560 builds)
pts_file = K1.pts_file
q_file = lambda n: '%s/q_%s.csv' % (TOP, n)


def base_env():
    sys.path.insert(0, os.path.join(HERE, '..', 'Base_1')); os.environ['BASE_GPU'] = '1'
    import base_common as B
    return B


def prog(variant, n, extra, tolerate=False):
    B = base_env(); B.idle_check(); d = '%s/prog_%s' % (TOP, variant)
    p = subprocess.run(['timeout', '-k', '2', '600', d + '/knn_host', pts_file(n), q_file(n), str(K), repr(SETS[n]['r0'])], cwd=d, env=dict(B.env(), **extra), capture_output=True, text=True)
    open('%s/prog_%s_%s_%s.txt' % (RAW, variant, n, O.stamp()), 'x').write(p.stdout + p.stderr)
    if p.returncode and not tolerate: sys.exit('STOP program %s %s\n%s' % (variant, n, (p.stdout + p.stderr)[-2000:]))
    return p


def data():
    K1.SETS = SETS
    K1.data()
    for v in ('asis', 'written', 'fixed', 'fixedreg', 'fixedg', 'fixedregg', 'fixedgu', 'fixedreggu', 'fixedgub', 'fixedreggub'): M.make('%s/prog_%s' % (TOP, v), v)


# ---------------------------------------------------------------- CPU truth
_truth = {}


def truth(n):
    if n not in _truth:
        from scipy.spatial import cKDTree
        P = K1.load(n, 'pts'); Q = K1.load(n, 'q')
        _, i = cKDTree(P.astype(np.float64)).query(Q.astype(np.float64), k=K, workers=-1)
        x = P[i].astype(np.float64) - Q[:, None, :]
        _truth[n] = (P, Q, np.sort((x ** 2).sum(2), 1))
    return _truth[n]


def wrong(n, ids, d):
    """Queries whose final list is not exact: the stored distances and the distances recomputed from the ids must both be the 16 nearest (relative 1e-5), ids distinct and valid."""
    P, Q, td2 = truth(n)
    close = lambda a: (np.abs(np.sort(a, 1) - td2) <= 1e-5 * td2 + 1e-15).all(1)
    ok = (ids < len(P)).all(1) & close(d.astype(np.float64))
    s = np.sort(ids.astype(np.int64), 1); ok &= (s[:, 1:] != s[:, :-1]).all(1)
    x = P[np.minimum(ids, len(P) - 1)].astype(np.float64) - Q[:, None, :]
    ok &= close((x ** 2).sum(2))
    return int((~ok).sum())


# ---------------------------------------------------------------- task 1
def written():
    out = {}
    for n, s in SETS.items():
        r = out[n] = {}
        p = prog('asis', n, {}, tolerate=True)
        lines = (p.stdout + p.stderr).strip().splitlines()
        r['asis'] = dict(exit=p.returncode, rounds=len(re.findall(r'\[Round', p.stdout)), last=lines[-3:])
        print(n, 'unchanged: exit', p.returncode, '|', ' / '.join(lines[-3:]), flush=True)
        if p.returncode < 0 or p.returncode in (124, 137): sys.exit('STOP: signal or timeout')
        tag = '%s/w_%s' % (TOP, n)
        p = prog('written', n, {'KNNHEAP': tag})
        fi = np.zeros((s['q'], K), np.uint32); fd = np.full((s['q'], K), 3.4028235e38, np.float32); rd = 0; act = []
        while os.path.exists('%s_r%d.bin' % (tag, rd + 1)):
            rd += 1
            a = np.fromfile('%s_r%d.bin' % (tag, rd), np.uint32); na = int(a[1]); idx = a[2:2 + na]; h = a[2 + na:].reshape(na, 2 * K)
            fi[idx] = h[:, 0::2]; fd[idx] = h[:, 1::2].copy().view(np.float32); act.append(na)   # a query's last round wins
        r['written'] = dict(rounds=rd, launched=act, wrong=wrong(n, fi, fd), queries=s['q'], log=re.findall(r'\[Round \d+\] Active=\d+', p.stdout))
        print(n, 'three fixes, heaps never reset: rounds %d, wrong %d of %d' % (rd, r['written']['wrong'], s['q']), flush=True)
    json.dump(out, open('%s/written_%s.json' % (RAW, O.stamp()), 'x'), indent=1)


# ---------------------------------------------------------------- our builds
KNN4 = os.environ.get('KNN4', '') == '1'   # four candidates per lane per inner iteration (build_rtnn.py --knn4)


def bdir(cap, what):
    return '%s/full%s_c%d%s' % (TOP, '4' if KNN4 else '', cap, what)


def hopts(cap):
    return ['--recpts', '--compact', '--cap', str(cap), '--knn', 'full', '--test-r2', HUGE, '--dir-x', '--ptx', 'rtnn_dev_dirx.ptx', '--knn-tree', '--nocpu']


def build():
    for cap in CAPS:
        for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, 1000)):
            path = bdir(cap, what)
            fl = ['--timing', '--fix', '3', '--sched', '--cap', str(cap), '--knn', 'full'] + (['--knn4'] if KNN4 else [])
            p = subprocess.run([O.VENV, O.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', path, '--rounds', str(rounds)] + fl, capture_output=True, text=True, env=O.ENV)
            if p.returncode: sys.exit(p.stdout + p.stderr)
            c = subprocess.run([O.VENV, O.S3 + '/check_seq.py', path], capture_output=True, text=True, env=O.ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (path, c.stdout[-3000:]))
            print(path, 'check_seq ALL PASS', open(path + '.checked').read().strip()[:16], flush=True)


def round_args(n, r, qfile, blocks):
    return ['--load-pts', pts_file(n), '--load-q', qfile, '--r', repr(r), '--warps', '4', '--blocks', str(blocks)]


def e2e_args(n, reps, extra):
    return ['--load-pts', pts_file(n), '--r', repr(SETS[n]['r0']), '--warps', '4', '--blocks', '1', '--e2e', str(reps), '--e2e-q', q_file(n)] + extra


def cases(cap):
    h = ['--mode', 'inject', '--stats-only'] + hopts(cap)
    s0, r5 = bdir(cap, '_s0'), bdir(cap, 'r5_s0')
    out = [(s0, [RAW, 's0_c%d_%s' % (cap, k)] + h + a) for k, a in A.SMALL.items() if k != 'cap']
    out += [(r5, [RAW, 's0r5_c%d_%s' % (cap, k), '--inject-rounds', '5'] + h + a) for k, a in A.SMALL.items() if k != 'cap']
    for n, s in SETS.items():
        out.append((s0, [RAW, 's0_c%d_%s' % (cap, n)] + h + round_args(n, s['r0'], q_file(n), min(s['q'] // LANES, 512))))
        out.append((r5, [RAW, 's0r5_c%d_%s' % (cap, n), '--inject-rounds', '5'] + h + round_args(n, s['r0'], q_file(n), 4)))
        if cap == 64:   # the end to end host path: every tree build, address read, table and image, no launch of ttu_one
            out.append((s0, [RAW, 's0_e2edry_%s' % n, '--mode', 'real', '--stats-only'] + hopts(cap) + e2e_args(n, 1, ['--e2e-dry'])))
    return out


def gate():
    for cap in CAPS:
        s1 = bdir(cap, '_s1')
        k = stagegate.suite(s1, cases(cap), A.WRAP, env=O.ENV)
        print('stage 0 cap', cap, 'passed: %d cases, marker for %s' % (k, stagegate.sha(s1)[:16]), flush=True)


def variants():
    """The end to end build (cap 64) against the base (cap 512) on a hit input and a miss input through the standard path (compact builds record no cycles)."""
    for case in ('one', 'miss', 'c1'):
        res = {}
        for cap in (512, 64):
            hf = '%s/vheap_c%d_%s_%s.bin' % (RAW, cap, case, O.stamp())
            j = O.invoke(bdir(cap, '_s1'), 'v_c%d_%s' % (cap, case), ['--mode', 'real', '--stats-only', '--dump-heap', hf] + hopts(cap) + A.SMALL[case], tolerate=True)
            if j['unfinished'] or j['bad_ours_vs_cpu']: sys.exit('STOP %s cap %d: %s' % (case, cap, j['bad_ours_vs_cpu']))
            res[cap] = (np.fromfile(hf, np.uint32), j)
        a, b = res[512][0], res[64][0]
        print('%-4s cap 64 against base: output words %s, offered total %d, sessions %.3f / %.3f' % (case, 'equal' if np.array_equal(a, b) else 'DIFFER', int(a.reshape(-1, 35)[:, 0].sum()), res[512][1]['mean_sessions'], res[64][1]['mean_sessions']), flush=True)
        if not np.array_equal(a, b): sys.exit('STOP variant differs')


# ---------------------------------------------------------------- end to end
def warm():
    w = subprocess.run([TOP + '/warm', '2000'], env=dict(O.ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1'), capture_output=True, text=True, timeout=30)
    if w.returncode: sys.exit('warm failed')


def lists_of(path):
    a = np.fromfile(path, np.uint32).reshape(-1, 32)
    return a


def ours(n, reps, extra, label):
    lf = '%s/lists_ours_%s_%s.bin' % (RAW, n, O.stamp())
    j = O.invoke(bdir(64, '_s1'), label, ['--mode', 'real', '--stats-only'] + hopts(64) + e2e_args(n, reps, ['--e2e-lists', lf] + extra), tolerate=True)
    if j['ttu_status'] != 'no error' or j['unfinished']: sys.exit('STOP e2e %s: %s unfinished %d' % (n, j['ttu_status'], j['unfinished']))
    a = lists_of(lf)
    return j, a[:, :16].copy(), a[:, 16:].copy().view(np.float32)


def first():
    """Smallest launch first: 128 queries, round 1. A query the stop rule accepts must be exact."""
    for n, s in SETS.items():
        j, ids, d = ours(n, 1, ['--e2e-first'], 'e2efirst_%s' % n)
        P, Q, td2 = truth(n); nq = len(ids)
        done = (ids < len(P)).all(1) & (d[:, 15] <= np.float32(s['r0']) * np.float32(s['r0']))
        bad = int((~(np.abs(np.sort(d[done].astype(np.float64), 1) - td2[:nq][done]) <= 1e-5 * td2[:nq][done] + 1e-15).all(1)).sum())
        print(n, 'first block: %d of %d queries accepted by the stop rule, wrong among them %d' % (int(done.sum()), nq, bad), flush=True)
        if bad: sys.exit('STOP')


REPS = 11   # the first search is discarded: median of 10


def timing(programs=(('program', 'fixed'), ('register heap program', 'fixedreg')), only=None, tag='e2e'):
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = {}
    for n, s in SETS.items():
        if only and n != only: continue
        res = out[n] = {}
        for what, v in programs:
            warm()
            lf = '%s/lists_%s_%s_%s.bin' % (RAW, v, n, O.stamp())
            p = prog(v, n, {'E2E': str(REPS), 'LISTS': lf})
            rows = []
            for line in p.stdout.splitlines():
                if line.startswith('E2E '):
                    t = line.split()[1:]; rows.append({t[i]: float(t[i + 1]) for i in range(0, len(t), 2)})
            a = np.fromfile(lf, np.uint32).reshape(-1, 32)
            res[what] = dict(reps=rows, lists=lf, wrong=wrong(n, a[:, 0::2].copy(), a[:, 1::2].copy().view(np.float32)))
            print(n, what, 'rounds', int(rows[-1]['rounds']), 'left', int(rows[-1]['left']), 'wrong', res[what]['wrong'], flush=True)
        warm()
        j, ids, d = ours(n, REPS, [], 'e2e_%s' % n)
        res['ours'] = dict(reps=j['reps'], wrong=wrong(n, ids, d), left=max(x['left_active'] for x in j['reps']))
        print(n, 'ours rounds', len(j['reps'][-1]['rounds']), 'left', res['ours']['left'], 'wrong', res['ours']['wrong'], flush=True)
    json.dump(out, open('%s/%s_%s.json' % (RAW, tag, O.stamp()), 'x'), indent=1)
    table(out)


# ---------------------------------------------------------------- four candidates per lane (model/predictions_knn4.md)
def with4(flag, f):
    global KNN4
    old, KNN4 = KNN4, flag
    try: return f()
    finally: KNN4 = old


def cmp4():
    """4 wide against the base, same host binary: every output word (offered count, sessions, rounds left, 16 ids, 16 distances) on a hit input of one warp, a far (miss) input and 4,096 hit queries."""
    for case in ('one', 'miss', 'c1'):
        res = {}
        for flag in (False, True):
            hf = '%s/vheap4_%d_%s_%s.bin' % (RAW, flag, case, O.stamp())
            j = with4(flag, lambda: O.invoke(bdir(64, '_s1'), 'v4_%d_%s' % (flag, case), ['--mode', 'real', '--stats-only', '--dump-heap', hf] + hopts(64) + A.SMALL[case], tolerate=True))
            if j['unfinished'] or j['bad_ours_vs_cpu']: sys.exit('STOP %s knn4=%s: %s' % (case, flag, j['bad_ours_vs_cpu']))
            res[flag] = (np.fromfile(hf, np.uint32), j)
        a, b = res[False][0], res[True][0]
        print('%-4s 4 wide against base: output words %s, offered total %d, sessions %.3f / %.3f' % (case, 'equal' if np.array_equal(a, b) else 'DIFFER', int(a.reshape(-1, 35)[:, 0].sum()), res[False][1]['mean_sessions'], res[True][1]['mean_sessions']), flush=True)
        if not np.array_equal(a, b): sys.exit('STOP 4 wide differs')


def time4():
    """Base and 4 wide end to end, back to back, two passes."""
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = []
    for ps in (1, 2):
        for n in SETS:
            for flag in (False, True):
                warm()
                j, ids, d = with4(flag, lambda: ours(n, REPS, [], 'e2e4_%d_%s' % (flag, n)))
                rows = j['reps'][1:]; w = wrong(n, ids, d)
                m = {k: st.median(x[k] for x in rows) for k in ['total'] + ROWS}
                tot = [x['total'] for x in rows]
                out.append(dict(session=ps, input=n, knn4=flag, wrong=w, left=max(x['left_active'] for x in j['reps']), reps=j['reps']))
                print('pass %d %-7s %-6s wrong %d | total %.2f (%.2f to %.2f) | launch %.4f | table %.3f extra %.3f download %.3f other %.3f build %.3f' % (
                    ps, n, '4 wide' if flag else 'base', w, m['total'], min(tot), max(tot), m['search_launch'], m['point_table'], m['extra_optix_launch'], m['download'], m['prep_upload'] + m['host'], m['tree_build']), flush=True)
                if w or out[-1]['left']: sys.exit('STOP wrong')
    json.dump(out, open('%s/e2e4_%s.json' % (RAW, O.stamp()), 'x'), indent=1)


ROWS = ['tree_build', 'extra_optix_launch', 'point_table', 'prep_upload', 'search_launch', 'download', 'host']


def table(T):
    for n, res in T.items():
        names = list(res)
        rows = {w: res[w]['reps'][1:] for w in names}
        m = lambda w, f: st.median(f(x) for x in rows[w])
        print('\n%s (%d points, %d queries, K 16), ms, median of %d\n| | %s |' % (n, SETS[n]['n'], SETS[n]['q'], len(rows[names[0]]), ' | '.join(names)))
        for label, ks in (('point table', ['point_table']), ('extra OptiX launch', ['extra_optix_launch']), ('search launches', ['search_launch']), ('downloads', ['download']), ('other host work', ['prep_upload', 'host']), ('tree builds', ['tree_build'])):
            print('| %s | %s |' % (label, ' | '.join('%.2f' % m(w, lambda x: sum(x.get(k, 0.0) for k in ks)) for w in names)))
        print('| total | %s |' % ' | '.join('%.2f (%.2f to %.2f)' % (m(w, lambda x: x['total']), min(x['total'] for x in rows[w]), max(x['total'] for x in rows[w])) for w in names))
        print('| wrong | %s |' % ' | '.join(str(res[w]['wrong']) for w in names))


G = (('program', 'fixedg'), ('register heap program', 'fixedregg'))


U = (('program', 'fixedgu'), ('register heap program', 'fixedreggu'))


def report():
    T = json.load(open(sorted(glob.glob(RAW + '/e2e_2*.json'))[-1]))
    for n, res in T.items():
        print('\n%s: %d points, %d queries, K 16: whole search, ms, median of 10 warm searches (minimum to maximum for the totals)' % (n, SETS[n]['n'], SETS[n]['q']))
        names = ('program', 'register heap program', 'ours')
        warm_rows = {w: res[w]['reps'][1:] for w in names}
        print('| | ' + ' | '.join(names) + ' |\n|---|---|---|---|')
        for row in ROWS[1:]:
            print('| %s | %s |' % (row.replace('_', ' '), ' | '.join('%.3f' % st.median(x[row] for x in warm_rows[w]) if row in warm_rows[w][0] else 'none' for w in names)))
        for label, f in (('total without tree builds', lambda x: x['total'] - x['tree_build']), ('tree builds', lambda x: x['tree_build']), ('total', lambda x: x['total'])):
            v = {w: [f(x) for x in warm_rows[w]] for w in names}
            print('| **%s** | %s |' % (label, ' | '.join('%.2f (%.2f to %.2f)' % (st.median(v[w]), min(v[w]), max(v[w])) for w in names)))
        print('| wrong against CPU exact | %s |' % ' | '.join(str(res[w]['wrong']) for w in names))
        print('first (discarded) search, total ms: ' + ', '.join('%s %.2f' % (w, res[w]['reps'][0]['total']) for w in names))
        print('our rounds (round, radius, active, active after):', res['ours']['reps'][-1]['rounds'])


# ---------------------------------------------------------------- distance bits (CPU, from dumped heaps)
def bits():
    F = np.float32

    def fma(a, b, c):   # one rounding: exact in float64 here (the product of two floats is exact; the sum is rounded to float64, then to float)
        return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(F)

    for n in SETS:
        P, Q, _ = truth(n)
        sets = {}
        a = np.fromfile('%s/w_%s_r1.bin' % (TOP, n), np.uint32); na = int(a[1]); h = a[2 + na:].reshape(na, 2 * K)
        sets['program (round 1)'] = (a[2:2 + na], h[:, 0::2], h[:, 1::2])
        o = np.fromfile(sorted(glob.glob(RAW + '/lists_ours_%s_*.bin' % n))[-1], np.uint32).reshape(-1, 32)
        sets['ours (final lists)'] = (np.arange(len(o)), o[:, :16], o[:, 16:])
        f = np.fromfile(sorted(glob.glob(RAW + '/lists_fixed_%s_*.bin' % n))[-1], np.uint32).reshape(-1, 32)
        sets['program (final lists)'] = (np.arange(len(f)), f[:, 0::2], f[:, 1::2])
        for who, (qi, ids, db) in sets.items():
            m = ids < len(P)
            q = np.repeat(Q[qi][:, None, :], K, 1)[m]; p = P[ids[m]]; got = db[m]
            x, y, z = (q - p).T
            forms = {'(x*x+y*y)+z*z, no fma': (x * x + y * y) + z * z}
            c = dict(x=x, y=y, z=z)
            for i, j, k in (('x', 'y', 'z'), ('y', 'x', 'z'), ('x', 'z', 'y'), ('z', 'x', 'y'), ('y', 'z', 'x'), ('z', 'y', 'x')):
                forms['fma(%s,%s,fma(%s,%s,%s*%s))' % (k, k, j, j, i, i)] = fma(c[k], c[k], fma(c[j], c[j], c[i] * c[i]))
            for i, j, k in (('x', 'y', 'z'), ('x', 'z', 'y'), ('y', 'z', 'x')):
                forms['fma(%s,%s,%s*%s+%s*%s)' % (k, k, i, i, j, j)] = fma(c[k], c[k], c[i] * c[i] + c[j] * c[j])
            share = {f: float((v.view(np.uint32) == got).mean()) for f, v in forms.items()}
            best = sorted(share.items(), key=lambda t: -t[1])[:3]
            print('%-7s %-21s %9d entries | ' % (n, who, int(m.sum())) + ' | '.join('%s %.4f%%' % (f, 100 * v) for f, v in best), flush=True)
        # list against list: the three versions' final lists
        r = np.fromfile(sorted(glob.glob(RAW + '/lists_fixedreg_%s_*.bin' % n))[-1], np.uint32).reshape(-1, 32)
        lists = {'program': (f[:, 0::2], f[:, 1::2]), 'register heap': (r[:, 0::2], r[:, 1::2]), 'ours': (o[:, :16], o[:, 16:])}
        ib, db = lists['program']
        for who in ('register heap', 'ours'):
            ia, da = lists[who]
            x, y = da.view(np.float32).astype(np.float64), db.view(np.float32).astype(np.float64)
            below = lambda i, d: np.sort(np.where(d < d[:, 15:16] * (1 - 1e-6), i.astype(np.int64), -1), 1)
            print('%-7s %s against program: queries with distances apart by more than 1e-6: %d, with different ids below the 16th: %d, bit equal distances %.2f%%, largest gap %d units in the last place' % (
                n, who, int((~(np.abs(x - y) <= 1e-6 * y).all(1)).sum()), int((~(below(ia, x) == below(ib, y)).all(1)).sum()), 100 * float((da == db).mean()), int(np.abs(da.astype(np.int64) - db.astype(np.int64)).max())), flush=True)


UB = (('program', 'fixedgub'), ('register heap program', 'fixedreggub'))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'time5': lambda: timing(UB, sys.argv[2] if len(sys.argv) > 2 else None, 'e2eub'), 'time3': lambda: timing(U, sys.argv[2] if len(sys.argv) > 2 else None, 'e2eu'), 'progs': lambda: [M.make('%s/prog_%s' % (TOP, v), v) for _, v in U], 'time2': lambda: timing(G, sys.argv[2] if len(sys.argv) > 2 else None, 'e2eg'), 'written': written, 'build': build, 'gate': gate, 'variants': variants, 'first': first, 'time': timing, 'cmp4': cmp4, 'time4': time4, 'report': report, 'bits': bits}[sys.argv[1]]()
