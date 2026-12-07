"""SwHw_1 (predictions: model/predictions_sw_vs_hw.md): software walk of OptiX's own tree (plain CUDA kernel sw_walk in rtnn_host.cu) against our rehosted RT unit radius search (ttu_one) and OptiX, one process, RTX 6000 Ada GPU 1.
Inputs (F551 sizes, every neighbor stored, as Slot_1): uniform 262,144 points r 0.021 (queries = points); Porto 1M points, 65,536 queries, r = 3e-5 / range.
    /usr/bin/python3 run.py data | build | gate | small | time | block | power | report
Every GPU run goes through rtnn_run.py (stage 0 marker, idle GPU, timeout -k 2 30). The software kernel never launches a TTU instruction; runs with --optix-only do not launch ttu_one at all.
Run each step alone, never chained through a pipe (set -o pipefail)."""
import glob, importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


K3 = load_mod('k3', os.path.join(HERE, '..', 'Knn_3', 'run.py'))
K1, A, O, stagegate = K3.K1, K3.A, K3.O, K3.stagegate
sys.path.insert(0, os.path.join(HERE, '..', 'Energy_2'))
import sampler  # noqa: E402
TOP = '/dev/shm/swhw'; RAW = '/local/scratch/a/cashman3/raw/swhw'
for m in (K3, K1, A, O): m.TOP = TOP; m.RAW = RAW
K3.CAPS = (64,)
O.ENV['RTNN_NO_GAS'] = '1'
PRO = lambda n: 'rad_' + n
SETS = K3.SETS
med = st.median


def rinfo(): return json.load(open(TOP + '/rinfo.json'))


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


def rargs(n):
    i = rinfo()[n]
    if n == 'uniform': return A.UNI + ['--qpts']
    return ['--load-pts', K1.pts_file(n), '--load-q', K3.q_file(n), '--r', repr(i['r']), '--warps', '8', '--blocks', '256', '--nocpu']


def build():
    for n in SETS:
        cap = rinfo()[n]['cap']
        for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, 1000)):
            A.build_one(PRO(n) + what, 'sched', cap, stage, rounds)


def gate():
    """Stage 0 of every radius build (their own cases), as Slot_1 without the reorder variants."""
    for n in SETS:
        i = rinfo()[n]; cap = i['cap']; h = ['--mode', 'inject', '--stats-only'] + A.hopts('sched', cap)
        s0, r5 = '%s/%s_s0' % (TOP, PRO(n)), '%s/%sr5_s0' % (TOP, PRO(n))
        cs = [(s0, [RAW, 's0_%s' % PRO(n)] + h + rargs(n)), (r5, [RAW, 's0r5_%s' % PRO(n), '--inject-rounds', '5'] + h + A.C1(0.9, 8, 16))]
        k = stagegate.suite('%s/%s_s1' % (TOP, PRO(n)), cs, A.WRAP, env=O.ENV)
        print('radius %s stage 0: %d cases, marker for %s' % (n, k, stagegate.sha('%s/%s_s1' % (TOP, PRO(n)))[:16]), flush=True)


def small():
    """Smallest launches first: OptiX only, 1,024 queries (one block of 8 warps x 4 blocks), software walk checked against OptiX; hit and miss queries are both in the point set (queries = points: every query has a hit, itself)."""
    for n in SETS:
        i = rinfo()[n]; a = rargs(n)
        if n == 'uniform': a = ['--pts', '262144', '--r', '0.021', '--seed', '12', '--warps', '4', '--blocks', '8', '--qpts']
        else: a = [x for x in a]; a[a.index('--blocks') + 1] = '8'; a[a.index('--warps') + 1] = '4'
        j = O.invoke('%s/%s_s1' % (TOP, PRO(n)), 'sw_small_%s' % n, ['--mode', 'real', '--stats-only', '--optix-only', '--sw', '3'] + A.hopts('sched', i['cap']) + a)
        print(n, 'small: sw bad', j['sw_bad_vs_optix'], 'overflow', j['sw_overflow'], 'nodes/q %.2f cand/q %.2f' % (j['sw_nodes_per_query'], j['sw_candidates_per_query']), flush=True)
        if j['sw_bad_vs_optix'] or j['sw_overflow']: sys.exit('STOP software walk wrong on the small launch')


def ttusmall():
    """smallest TTU launches first on each stage 1 build (one warp hit, 128 lane miss, one block hit): ours, software and OptiX agree."""
    for n in SETS:
        i = rinfo()[n]
        for case in ('one', 'miss', 'c1'):
            j = O.invoke('%s/%s_s1' % (TOP, PRO(n)), 'sw_ttusmall_%s_%s' % (n, case), ['--mode', 'real', '--stats-only', '--sw', '3'] + A.hopts('sched', i['cap']) + A.SMALL[case])
            print(n, case, 'ours bad vs OptiX %d vs CPU %d | software bad %d | queries %d unfinished %s' % (j['bad_ours_vs_optix'], j['bad_ours_vs_cpu'], j['sw_bad_vs_optix'], j['queries'], j.get('unfinished')), flush=True)
            if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['sw_bad_vs_optix'] or j.get('unfinished'): sys.exit('STOP small TTU launch')


def timing():
    """warm launches, 11 per process (first discarded), 3 processes, passes alternate input order: OptiX, software and RT unit in ONE process."""
    out = []
    for ps in (1, 2, 3):
        for n in (SETS if ps % 2 else list(SETS)[::-1]):
            i = rinfo()[n]; K3.warm()
            j = O.invoke('%s/%s_s1' % (TOP, PRO(n)), 'sw_time_%s_p%d' % (n, ps), ['--mode', 'real', '--stats-only', '--repeat', '11', '--optix-repeat', '11', '--sw', '11'] + A.hopts('sched', i['cap']) + rargs(n))
            if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['capped_queries'] or j['sw_bad_vs_optix'] or j['sw_overflow']: sys.exit('STOP wrong %s %s' % (n, {k: j[k] for k in ('bad_ours_vs_optix', 'bad_ours_vs_cpu', 'capped_queries', 'sw_bad_vs_optix', 'sw_overflow')}))
            r = dict(pass_=ps, input=n, queries=i['q'], points=i['n'], ttu_ms=j['ttu_ms'], optix_ms=j['optix_ms'], sw_ms=j['sw_ms'], sw_nodes=j['sw_nodes_per_query'], sw_cands=j['sw_candidates_per_query'], optix_cands=j['optix_candidates'] / i['q'], sessions=j['mean_sessions'], checked=j['checked'])
            out.append(r)
            print('pass %d %-8s exact (ours, software vs OptiX, %d queries) | ours %.5f OptiX %.5f software %.5f ms (medians of 10) | sw nodes/query %.2f cand %.2f, OptiX cand %.2f, ours sessions %.2f' % (
                ps, n, j['checked'], med(r['ttu_ms'][1:]), med(r['optix_ms'][1:]), med(r['sw_ms'][1:]), r['sw_nodes'], r['sw_cands'], r['optix_cands'], r['sessions']), flush=True)
    json.dump(out, open('%s/swhw_time_%s.json' % (RAW, O.stamp()), 'x'))


def block():
    """software kernel block size (32, 64, 128; the kernel has launch bounds 128), OptiX only launches, 11 warm launches each, uniform and Porto."""
    out = []
    for n in SETS:
        i = rinfo()[n]
        for b in (32, 64, 128):
            K3.warm(); j = O.invoke('%s/%s_s1' % (TOP, PRO(n)), 'sw_block_%s_%d' % (n, b), ['--mode', 'real', '--stats-only', '--optix-only', '--sw', '11', '--sw-block', str(b)] + A.hopts('sched', i['cap']) + rargs(n))
            if j['sw_bad_vs_optix']: sys.exit('STOP wrong')
            out.append(dict(input=n, block=b, sw_ms=j['sw_ms'])); print(n, b, 'software median %.5f ms' % med(j['sw_ms'][1:]), flush=True)
    json.dump(out, open('%s/swhw_block_%s.json' % (RAW, O.stamp()), 'x'))


def power(secs=6):
    """sustained windows (>= secs) of each loop alone in its own process, NVML power samples every 10 ms integrated (energy counter not polled), idle measured before, gross and net energy per query:
    ours (ttu_one with the output refill, --sustain), software with the same refill, software without it (the kernel overwrites its output), the refill alone (same bytes). 2 repeats each, input order uniform then porto."""
    out = []
    for n in SETS:
        i = rinfo()[n]; nq = i['q']
        for who in ('ours', 'software', 'software_nomemset', 'memset_only') * 2:
            idle = sampler.idle(4.0); K3.warm()
            extra = {'ours': ['--repeat', '3', '--sustain', str(secs)], 'software': ['--optix-only', '--sw', '3', '--sw-sustain', str(secs)], 'software_nomemset': ['--optix-only', '--sw', '3', '--sw-sustain', str(secs), '--sw-nomemset'],
                     'memset_only': ['--optix-only', '--sw', '3', '--memset-sustain', str(secs)]}[who]
            with sampler.Sampler() as S:
                j = O.invoke('%s/%s_s1' % (TOP, PRO(n)), 'sw_pow_%s_%s' % (who, n), ['--mode', 'real', '--stats-only'] + extra + A.hopts('sched', i['cap']) + rargs(n))
            if who == 'ours': t0, t1, nl = j['sustain_t0'], j['sustain_t1'], j['sustain_launches']
            elif who == 'memset_only': t0, t1, nl = j['memset_t0'], j['memset_t1'], j['memset_launches']
            else: t0, t1, nl = j['sw_sustain_t0'], j['sw_sustain_t1'], j['sw_sustain_launches']
            if who == 'ours' and (j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu']): sys.exit('STOP ours wrong')
            if who != 'ours' and j['sw_bad_vs_optix']: sys.exit('STOP software wrong')
            e = S.energy(t0, t1); c, p, u = S.window(t0, t1)
            row = dict(who=who, input=n, points=i['n'], queries=nq, launches=nl, window_s=t1 - t0, ms_per_launch_loop=(t1 - t0) / nl * 1000, nvml_J=(e or 0) / 1000, mean_W=(e or 0) / 1000 / (t1 - t0), clock_median=st.median(c), clock_min=min(c), clock_max=max(c),
                       util_mean=st.mean(u), idle_W=idle, gross_uJ_per_query=(e or 0) * 1e3 / (nl * nq), net_uJ_per_query=((e or 0) / 1000 - idle * (t1 - t0)) * 1e6 / (nl * nq), memset_bytes=j.get('memset_bytes'))
            out.append(row); print(json.dumps(row), flush=True)
    json.dump(out, open('%s/swhw_power2_%s.json' % (RAW, O.stamp()), 'x'), indent=1)


def report():
    for f, key in (('swhw_time_*.json', 'time'),):
        rows = []
        for fn in sorted(glob.glob('%s/%s' % (RAW, f))): rows += json.load(open(fn))
        for n in SETS:
            R = [r for r in rows if r['input'] == n]
            if not R: continue
            def per(k): return [med(r[k][1:]) for r in R]
            o, s_, t = per('optix_ms'), per('sw_ms'), per('ttu_ms')
            print('%s (%d points, %d queries): ours %.5f (%s) | OptiX %.5f | software %.5f ms | software / ours %.2f, software / OptiX %.2f, ours / OptiX %.2f | processes %d' % (n, R[0]['points'], R[0]['queries'], med(t), ' '.join('%.5f' % x for x in t), med(o), med(s_), med(s_) / med(t), med(s_) / med(o), med(t) / med(o), len(R)))


if __name__ == '__main__':
    {'data': data, 'build': build, 'gate': gate, 'small': small, 'ttusmall': ttusmall, 'time': timing, 'block': block, 'power': power, 'report': report}[sys.argv[1]]()
