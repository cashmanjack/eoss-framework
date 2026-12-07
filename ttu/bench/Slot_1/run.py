"""Slot order timing (predictions: model/predictions_climb_slotorder.md task 2; F667 design step). tethys, RTX 4090 GPU 1. Raw on home scratch, timestamped, never overwritten.
--reorder MODE of rtnn_host (rtnn_reorder.h) puts the children of every node of every GAS in another slot order right after its build (every kNN round too).
Orders: orig, slot (control: BFS layout, slot order kept), dense (most points first), near (nearest the data centre first).
Inputs: kNN K 16 exact, end to end (Knn_3 build): uniform 262,144 (queries = points), Porto 1M with its first 65,536 points as queries.
        radius search (F551 sizes, every neighbor stored): uniform 262,144 r 0.021; Porto 1M, 65,536 queries, r = 3e-5 / range.

    /usr/bin/python3 run.py data | build | gate | knn | radius | sets | report
Every GPU run goes through rtnn_run.py (stage 0 marker, idle GPU, timeout -k 2 30). Run each step alone, never chained through a pipe."""
import glob, importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


K3 = load_mod('k3', os.path.join(HERE, '..', 'Knn_3', 'run.py'))
K1, A, O, stagegate = K3.K1, K3.A, K3.O, K3.stagegate
TOP = '/dev/shm/slot'; RAW = '/home/min/a/cashman3/raw/slot'
for m in (K3, K1, A, O): m.TOP = TOP; m.RAW = RAW
A.DATA = '/dev/shm/boxcost/'   # porto1m.csv (raw longitude, latitude, 0) on tethys
K3.CAPS = (64,)                 # only the end to end build
O.ENV['E2E_STATS'] = '1'; O.ENV['RTNN_NO_GAS'] = '1'
ORDERS = ('orig', 'slot', 'dense', 'near')
PRO = lambda n: 'rad_' + n
SETS = K3.SETS


def rinfo():
    return json.load(open(TOP + '/rinfo.json'))


def data():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    K1.SETS = SETS; K1.data()
    from scipy.spatial import cKDTree
    S = np.loadtxt(A.DATA + 'porto1m.csv', delimiter=',', dtype=np.float64); s = float((S.max(0) - S.min(0)).max())
    out = {}
    for n, r in (('uniform', float(np.float32(0.021))), ('porto', float(np.float32(3e-5 / s)))):
        P = K1.load(n, 'pts'); Q = K1.load(n, 'q'); t = cKDTree(P.astype(np.float64))
        c = t.query_ball_point(Q.astype(np.float64), r, return_length=True, workers=16); mx = int(c.max())
        out[n] = dict(r=r, n=len(P), q=len(Q), mean=float(c.mean()), max=mx, cap=64 if mx <= 64 else (mx + 16 + 255) // 256 * 256)
        print(n, json.dumps(out[n]), flush=True)
    json.dump(out, open(TOP + '/rinfo.json', 'w'), indent=1)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    for n in SETS:   # the first 1,024 queries of each input for the candidate set comparison (8 blocks of 4 warps)
        with open('%s/q1024_%s.csv' % (TOP, n), 'w') as f: f.writelines(open(K3.q_file(n)).readlines()[:1024])


def rargs(n):
    i = rinfo()[n]
    if n == 'uniform': return A.UNI + ['--qpts']
    return ['--load-pts', K1.pts_file(n), '--load-q', K3.q_file(n), '--r', repr(i['r']), '--warps', '8', '--blocks', '256', '--nocpu']


def build():
    K3.build()   # kNN, cap 64, three builds (s0, r5_s0, s1), check_seq each
    for n in SETS:
        cap = rinfo()[n]['cap']
        for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, 1000)):
            A.build_one(PRO(n) + what, 'sched', cap, stage, rounds)


def gate():
    """Stage 0 of every build, including reorder variants (near, dense) of the end to end dry run and the small inject cases."""
    cs = K3.cases(64)
    extra = []
    for b, a in cs:
        if 'e2edry' in a[1] or a[1].startswith('s0_c64_'):
            for m in ('slot', 'near', 'dense'): extra.append((b, [a[0], a[1] + '_ro_' + m] + a[2:] + ['--reorder', m]))
    k = stagegate.suite(K3.bdir(64, '_s1'), cs + extra, A.WRAP, env=O.ENV)
    print('kNN stage 0: %d cases (%d with a reorder), marker for %s' % (k, len(extra), stagegate.sha(K3.bdir(64, '_s1'))[:16]), flush=True)
    for n in SETS:
        i = rinfo()[n]; cap = i['cap']; h = ['--mode', 'inject', '--stats-only'] + A.hopts('sched', cap)
        s0, r5 = '%s/%s_s0' % (TOP, PRO(n)), '%s/%sr5_s0' % (TOP, PRO(n))
        cs = [(s0, [RAW, 's0_%s' % PRO(n)] + h + rargs(n)), (r5, [RAW, 's0r5_%s' % PRO(n), '--inject-rounds', '5'] + h + A.C1(0.9, 8, 16))]
        cs += [(s0, [RAW, 's0_%s_ro_%s' % (PRO(n), m)] + h + rargs(n) + ['--reorder', m]) for m in ('slot', 'near', 'dense')]
        k = stagegate.suite('%s/%s_s1' % (TOP, PRO(n)), cs, A.WRAP, env=O.ENV)
        print('radius %s stage 0: %d cases, marker for %s' % (n, k, stagegate.sha('%s/%s_s1' % (TOP, PRO(n)))[:16]), flush=True)


def med(v):
    return st.median(v)


def small():
    """Smallest launches first, hit and miss rays (variant rule): one warp hit, 128 lanes miss, one block hit; each order against orig: heap words (offered, sessions, left, ids, distances)."""
    for case in ('one', 'miss', 'c1'):
        res = {}
        for m in ORDERS:
            hf = '%s/small_%s_%s_%s.bin' % (RAW, case, m, O.stamp())
            j = O.invoke(K3.bdir(64, '_s1'), 'slot_small_%s_%s' % (case, m), ['--mode', 'real', '--stats-only', '--dump-heap', hf] + K3.hopts(64) + A.SMALL[case] + ['--reorder', m], tolerate=True)
            if j['unfinished'] or j['bad_ours_vs_cpu']: sys.exit('STOP %s %s: %s' % (case, m, j['bad_ours_vs_cpu']))
            res[m] = (np.fromfile(hf, np.uint32).reshape(-1, 35), j)
        a = res['orig'][0]
        for m in ORDERS[1:]:
            b = res[m][0]
            ids_eq = all(sorted(x[3:19]) == sorted(y[3:19]) for x, y in zip(a, b)); d_eq = np.array_equal(np.sort(a[:, 19:], 1), np.sort(b[:, 19:], 1))
            print('%-4s %-5s against orig: offered equal %s (%d / %d), heap id sets equal %s, heap distances equal %s, sessions/query %.3f / %.3f' % (
                case, m, np.array_equal(a[:, 0], b[:, 0]), a[:, 0].sum(), b[:, 0].sum(), ids_eq, d_eq, res['orig'][1]['mean_sessions'], res[m][1]['mean_sessions']), flush=True)
            if not (ids_eq and d_eq): sys.exit('STOP heaps differ')


def knn(reps=K3.REPS):
    """Exact kNN K 16, end to end, original against reordered, two passes in alternating order; first search discarded."""
    out = []
    for ps in (1, 2):
        for n in SETS:
            for m in (ORDERS if ps == 1 else ORDERS[::-1]):
                K3.warm()
                j, ids, d = K3.ours(n, reps, ['--reorder', m], 'slot_knn_%s_%s_p%d' % (n, m, ps))
                w = K3.wrong(n, ids, d); rows = j['reps'][1:]; nq = SETS[n]['q']
                r = dict(pass_=ps, input=n, order=m, wrong=w, left=max(x['left_active'] for x in j['reps']), rounds=len(j['reps'][-1]['rounds']), reps=j['reps'],
                         sessions_per_query=j['reps'][0]['st_sessions'] / nq, candidates_per_query=j['reps'][0]['st_offered'] / nq)
                out.append(r)
                print('pass %d %-7s %-5s wrong %d left %d rounds %d | sessions/query %.2f candidates/query %.1f | total %.3f (%.3f to %.3f) launches %.3f builds %.3f (incl reorder) other %.3f ms' % (
                    ps, n, m, w, r['left'], r['rounds'], r['sessions_per_query'], r['candidates_per_query'], med([x['total'] for x in rows]), min(x['total'] for x in rows), max(x['total'] for x in rows),
                    med([x['search_launch'] for x in rows]), med([x['tree_build'] for x in rows]), med([x['total'] - x['search_launch'] - x['tree_build'] for x in rows])), flush=True)
                if w or r['left']: sys.exit('STOP wrong or unfinished')
    json.dump(out, open('%s/slot_knn_%s.json' % (RAW, O.stamp()), 'x'))


def radius():
    out = []
    for ps in (1, 2, 3):
        for n in SETS:
            i = rinfo()[n]
            for m in (ORDERS if ps % 2 else ORDERS[::-1]):
                K3.warm()
                j = O.invoke('%s/%s_s1' % (TOP, PRO(n)), 'slot_rad_%s_%s_p%d' % (n, m, ps), ['--mode', 'real', '--stats-only', '--repeat', '11', '--optix-repeat', '11'] + A.hopts('sched', i['cap']) + rargs(n) + ['--reorder', m])
                if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['capped_queries']: sys.exit('STOP radius wrong %s %s %s' % (n, m, {k: j[k] for k in ('bad_ours_vs_optix', 'bad_ours_vs_cpu', 'capped_queries')}))
                nq = i['q']
                r = dict(pass_=ps, input=n, order=m, ttu_ms=j['ttu_ms'], optix_ms=j['optix_ms'], mean_sessions=j['mean_sessions'], mean_neighbours=j['mean_neighbours'], cpu_mean_neighbours=i['mean'],
                         optix_candidates_per_query=j['optix_candidates'] / nq, checked=j['checked'])
                out.append(r)
                print('pass %d %-7s %-5s exact vs OptiX (%d queries) | sessions/query %.3f neighbours %.2f (CPU %.2f) OptiX candidates %.2f | ours %.5f ms OptiX %.5f ms' % (
                    ps, n, m, j['checked'], j['mean_sessions'], j['mean_neighbours'], i['mean'], r['optix_candidates_per_query'], med(j['ttu_ms'][1:]), med(j['optix_ms'][1:])), flush=True)
    json.dump(out, open('%s/slot_radius_%s.json' % (RAW, O.stamp()), 'x'))


def sets():
    """Candidate sets of OptiX and our unit on the first 1,024 queries of each input (round 1 radius of the kNN search, every offered point stored): the two sets equal per query, original and reordered."""
    out = []
    for n in SETS:
        for m in ORDERS:
            j = O.invoke(K3.bdir(64, '_s1'), 'slot_sets_%s_%s' % (n, m), ['--mode', 'real', '--stats-only'] + K3.hopts(64) + K3.round_args(n, SETS[n]['r0'], '%s/q1024_%s.csv' % (TOP, n), 8) + ['--reorder', m])
            out.append(dict(input=n, order=m, bad_ours_vs_optix=j['bad_ours_vs_optix'], checked=j['checked'], capped=j['capped_queries'], sessions=j['mean_sessions'], neighbours=j['mean_neighbours'], optix_candidates=j['optix_candidates']))
            print('%-7s %-5s %d queries: ours vs OptiX differ on %d | capped %d | sessions/query %.3f candidates/query (OptiX) %.2f' % (n, m, j['checked'], j['bad_ours_vs_optix'], j['capped_queries'], j['mean_sessions'], j['optix_candidates'] / j['checked']), flush=True)
            if j['bad_ours_vs_optix']: sys.exit('STOP sets differ')
    json.dump(out, open('%s/slot_sets_%s.json' % (RAW, O.stamp()), 'x'))


def report():
    for f, key in (('slot_knn_*.json', 'knn'), ('slot_radius_*.json', 'rad')):
        fs = sorted(glob.glob(RAW + '/' + f))
        if not fs: continue
        T = json.load(open(fs[-1])); print('\n' + fs[-1])
        for n in SETS:
            for m in ORDERS:
                rs = [r for r in T if r['input'] == n and r['order'] == m]
                if key == 'knn':
                    pm = [med([x['total'] for x in r['reps'][1:]]) for r in rs]; pl = [med([x['search_launch'] for x in r['reps'][1:]]) for r in rs]; pb = [med([x['tree_build'] for x in r['reps'][1:]]) for r in rs]
                    print('kNN %-7s %-5s sessions/q %.2f cand/q %.1f | total %s | launches %s | builds %s | wrong %d' % (n, m, rs[0]['sessions_per_query'], rs[0]['candidates_per_query'], ['%.3f' % x for x in pm], ['%.3f' % x for x in pl], ['%.3f' % x for x in pb], sum(r['wrong'] for r in rs)))
                else:
                    pm = [med(r['ttu_ms'][1:]) for r in rs]
                    print('rad %-7s %-5s sessions/q %.3f | ours ms %s median %.5f' % (n, m, rs[0]['mean_sessions'], ['%.5f' % x for x in pm], med(pm)))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'build': build, 'gate': gate, 'small': small, 'knn': knn, 'radius': radius, 'sets': sets, 'report': report}[sys.argv[1]]()
