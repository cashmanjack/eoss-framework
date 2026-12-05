"""Radius search with 1, 2, 4 and 8 candidates per lane per inner iteration (predictions: model/predictions_width.md). GPU 1. Raw on local scratch.
Inputs as Adapt_1 (F551): uniform 262,144 (queries = points, r 0.021) and Porto 1M with its first 65,536 points as queries; every neighbor stored; file order and RTNN's query order.

    /usr/bin/python3 run.py data | order | build | gate | variants | exact | time"""
import importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('adapt', os.path.join(HERE, '..', 'Adapt_1', 'run.py')); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
O, stagegate = A.O, A.stagegate
A.TOP = O.TOP = TOP = '/dev/shm/rw'; A.RAW = O.RAW = RAW = '/local/scratch/a/cashman3/raw/width'
A.SETS = SETS = ('uniform', 'porto')
WIDTHS = (1, 2, 4, 8)
FLAGS = {1: [], 2: ['--quad', '--width', '2'], 4: ['--quad'], 8: ['--quad', '--width', '8']}
HOST = {1: [], 2: ['--quad'], 4: ['--quad'], 8: ['--oct']}
hopts = lambda w, cap: ['--recpts', '--compact'] + HOST[w] + (['--cap', str(cap)] if cap != 64 else [])
caps = lambda: {n: i['cap'] for n, i in A.info().items()}
builds = lambda: [(w, c) for c in sorted({64} | set(caps().values())) for w in WIDTHS]
name = lambda w, c: 'w%d_c%d' % (w, c)
binp = lambda w, c, what: '%s/%s%s' % (TOP, name(w, c), what)


def build():
    for w, cap in builds():
        for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, 1000)):
            path = binp(w, cap, what)
            fl = ['--timing', '--fix', '3', '--sched'] + FLAGS[w] + (['--cap', str(cap)] if cap != 64 else [])
            p = subprocess.run([O.VENV, O.RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', path, '--rounds', str(rounds)] + fl, capture_output=True, text=True, env=O.ENV)
            if p.returncode: sys.exit(p.stdout + p.stderr)
            c = subprocess.run([O.VENV, O.S3 + '/check_seq.py', path], capture_output=True, text=True, env=O.ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (path, c.stdout[-3000:]))
            print(path, 'check_seq ALL PASS', open(path + '.checked').read().strip()[:16], flush=True)


def cases(w, cap):
    h = ['--mode', 'inject', '--stats-only'] + hopts(w, cap)
    s0, r5 = binp(w, cap, '_s0'), binp(w, cap, 'r5_s0')
    out = []
    if cap == 64:
        for k, a in A.SMALL.items():
            out += [(s0, [RAW, 's0_%s_%s' % (name(w, cap), k)] + h + a), (r5, [RAW, 's0r5_%s_%s' % (name(w, cap), k), '--inject-rounds', '5'] + h + a)]
        out += [(r5, [RAW, 's0r5cap_%s_%s' % (name(w, cap), rr), '--inject-rounds', '5'] + h + A.C1(rr, 8, 16)) for rr in ('0.5', '0.9')]
    else:
        out.append((r5, [RAW, 's0r5cap_%s' % name(w, cap), '--inject-rounds', '5'] + h + A.C1(0.9, 8, 16)))
    for n in SETS:
        if caps()[n] == cap:
            out += [(s0, [RAW, 's0_%s_%s_%s' % (name(w, cap), n, o)] + h + A.args(n, o)) for o in A.ORDERS]
    return out


def gate():
    for w, cap in builds():
        k = stagegate.suite(binp(w, cap, '_s1'), cases(w, cap), A.WRAP, env=O.ENV)
        print('stage 0', name(w, cap), 'passed: %d cases' % k, flush=True)


def invoke(w, cap, label, extra):
    j = O.invoke(binp(w, cap, '_s1'), label, ['--mode', 'real', '--stats-only'] + hopts(w, cap) + extra)
    if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['unfinished']: sys.exit('STOP wrong %s: ours vs OptiX %d, vs CPU %d' % (label, j['bad_ours_vs_optix'], j['bad_ours_vs_cpu']))
    return j


SAME = ('checked', 'mean_sessions', 'sessions_max', 'mean_neighbours', 'max_neighbours', 'capped_queries')


def variants():
    """Smallest first. Each width against width 1 on a hit input of one warp, a miss input, 4,096 hit queries and an input over the cap: counts and sessions (these builds record no cycles)."""
    for cap in sorted({c for _, c in builds()}):
        for case in (('one', 'miss', 'c1', 'cap') if cap == 64 else ('one', 'miss')):
            got = {w: invoke(w, cap, 'v_%s_%s' % (name(w, cap), case), A.SMALL[case]) for w in WIDTHS}
            for w in WIDTHS[1:]:
                d = [k for k in SAME if got[w][k] != got[1][k]]
                if d: sys.exit('STOP variant width %d cap %d %s differs in %s' % (w, cap, case, d))
            print('cap %-5d %-4s widths 1 2 4 8: mean neighbours %.2f, sessions %.2f, all equal; exact against OptiX' % (cap, case, got[1]['mean_neighbours'], got[1]['mean_sessions']), flush=True)


def cpu_wrong(path, P, Q, r):
    """Lists of --dump-lists (ours, then OptiX's, per query) against a CPU kd tree: every point inside r (1 - 1e-5 in squared distance) present, none beyond r (1 + 1e-5), no repeats."""
    from scipy.spatial import cKDTree
    a = np.fromfile(path, np.uint32); tree = cKDTree(P)
    lo = tree.query_ball_point(Q, r * np.sqrt(1 - 1e-5), workers=16); hi = tree.query_ball_point(Q, r * np.sqrt(1 + 1e-5), workers=16)
    at, bad = 0, 0
    for i in range(len(Q)):
        n = int(a[at]); ids = a[at + 1:at + 1 + n].tolist(); at += 1 + n; at += 1 + int(a[at])
        s = set(ids); bad += not (len(s) == n and s.issuperset(lo[i]) and s.issubset(hi[i]))
    assert at == len(a)
    return bad


def exact():
    info = A.info()
    for n in SETS:
        i = info[n]
        P = np.loadtxt(i['pts'], delimiter=',' if ',' in open(i['pts']).readline() else None, dtype=np.float64).astype(np.float32).astype(np.float64)
        for o in A.ORDERS:
            qf = i['pts'] if n == 'uniform' and o == 'file' else '%s/q_%s_%s.csv' % (TOP, n, o)
            Q = np.loadtxt(qf, delimiter=',' if ',' in open(qf).readline() else None, dtype=np.float64).astype(np.float32).astype(np.float64)
            for w in WIDTHS:
                lf = '%s/lists_%s_%s_%s_%s.bin' % (RAW, name(w, caps()[n]), n, o, O.stamp())
                j = invoke(w, caps()[n], 'full_%s_%s_%s' % (name(w, caps()[n]), n, o), A.args(n, o) + ['--dump-lists', lf])
                if j['capped_queries']: sys.exit('STOP capped')
                bad = cpu_wrong(lf, P, Q[:j['checked']], float(np.float32(i['r'])))
                os.remove(lf)   # our own list file of this run, scored; several are large
                print('FULL %-8s %-5s width %d: %d queries, wrong against CPU %d, against OptiX %d; mean neighbours %.2f, sessions %.2f' % (n, o, w, j['checked'], bad, j['bad_ours_vs_optix'], j['mean_neighbours'], j['mean_sessions']), flush=True)
                if bad: sys.exit('STOP wrong against CPU')


def timing():
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = {}
    for rep in range(3):
        for n in SETS:
            for o in A.ORDERS:
                for w in WIDTHS:
                    subprocess.run([TOP + '/warm', '2000'], env=dict(O.ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1'), check=True, capture_output=True, timeout=30)
                    j = invoke(w, caps()[n], 'time_%s_%s_%s_r%d' % (name(w, caps()[n]), n, o, rep), A.args(n, o) + ['--repeat', '7', '--optix-repeat', '11'])
                    t = st.median(j['ttu_ms'][1:]); out.setdefault('%s %s %d' % (n, o, w), []).append(dict(ttu_ms=t, optix_ms=st.median(j['optix_ms'][1:])))
                    print('TIME %-8s %-5s width %d rep %d %.5f ms (harness OptiX %.5f)' % (n, o, w, rep, t, st.median(j['optix_ms'][1:])), flush=True)
    json.dump(out, open('%s/time_%s.json' % (RAW, O.stamp()), 'x'), indent=1)
    for k, v in out.items():
        x = [y['ttu_ms'] for y in v]
        print('%-20s median %.4f (%.4f to %.4f) | harness OptiX %.4f' % (k, st.median(x), min(x), max(x), st.median(y['optix_ms'] for y in v)))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': A.data, 'order': A.order, 'build': build, 'gate': gate, 'variants': variants, 'exact': exact, 'time': timing}[sys.argv[1]]()
