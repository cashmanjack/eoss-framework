"""SwScale_1 (predictions: model/predictions_sw_scale.md): software walk of OptiX's own tree against our rehosted RT unit radius search, tree size 100k to 16M points, plus tuning of the software walk. RTX 6000 Ada GPU 1.
Uniform points in the unit cube, independent uniform queries (262,144 per launch, 8 warps x 1,024 blocks), r = 0.021 (262,144 / N)^(1/3): about 10.2 neighbors. Raw files in /dev/shm/swscale_raw (timestamped, never overwritten).
    /usr/bin/python3 run.py setup | build | gate | small N | tune | time | power | report      (each step alone, never chained through a pipe; set -o pipefail)
Every GPU run goes through rtnn_run.py (stage 0 marker, idle GPU, timeout -k 2 30)."""
import glob, importlib.util, json, math, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


SW = load_mod('swhw', os.path.join(HERE, '..', 'SwHw_1', 'run.py'))
K3, K1, A, O, stagegate, sampler = SW.K3, SW.K1, SW.A, SW.O, SW.stagegate, SW.sampler
TOP = '/dev/shm/swscale'; RAW = '/dev/shm/swscale_raw'
for m in (SW, K3, K1, A, O): m.TOP = TOP; m.RAW = RAW
O.ENV['RTNN_NO_GAS'] = '1'
SIZES = [100000, 262144, 1000000, 4000000, 16000000]
NQ_ARGS = ['--seed', '12', '--warps', '8', '--blocks', '1024']
med = st.median
BUILD = 'rad_sched'


def rad(n): return float(np.float32(0.021 * (262144.0 / n) ** (1 / 3)))   # F717's r 0.021 at 262,144 points (10.2 neighbors per random query), the same expected count at every N


def args(n, r=None, small=None):
    r = rad(n) if r is None else r
    base = ['--pts', str(n), '--r', repr(r)]
    if small: return base + ['--seed', '12', '--warps', '1', '--blocks', '1', '--nocpu']
    return base + NQ_ARGS + ([] if n > 300000 else [])


def bn(stage, r5=False): return '%s/%s%s_s%d' % (TOP, BUILD, 'r5' if r5 else '', stage)


def setup():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + O.RE, '-o', TOP + '/rtnn_host', O.RE + '/rtnn_host.cu', '-lcuda'], check=True, env=O.ENV)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', TOP + '/rtnn_dev.ptx', O.RE + '/rtnn_dev.cu'], check=True, env=O.ENV)
    t = load_mod('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py'))
    open(TOP + '/words.txt', 'w').write(' '.join(t.words_of('none')) + '\n')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    json.dump({str(n): rad(n) for n in SIZES}, open(TOP + '/radii.json', 'w'), indent=1); print('setup done', {n: rad(n) for n in SIZES})


def build():
    for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, 1000)):
        A.build_one(BUILD + what, 'sched', 64, stage, rounds)


def gate():
    """Stage 0 cases of the radius build (their own cases, as SwHw_1)."""
    h = ['--mode', 'inject', '--stats-only'] + A.hopts('sched', 64)
    s0, r5 = bn(0), bn(0, True)
    cs = [(s0, [RAW, 's0_%s' % BUILD] + h + A.UNI + ['--qpts']), (r5, [RAW, 's0r5_%s' % BUILD, '--inject-rounds', '5'] + h + A.C1(0.9, 8, 16))]
    k = stagegate.suite(bn(1), cs, A.WRAP, env=O.ENV)
    print('radius stage 0: %d cases, marker for %s' % (k, stagegate.sha(bn(1))[:12]), flush=True)


def inv(label, extra, n, r=None, small=None):
    return O.invoke(bn(1), label, ['--mode', 'real', '--stats-only'] + extra + A.hopts('sched', 64) + args(n, r, small))


def small(n):
    """smallest launches first at this tree size: OptiX only (one warp, hit radius and a radius 20 times smaller: almost every query empty), software variants against OptiX; then the unit on one warp, hit and miss."""
    n = int(n); r = rad(n)
    for tag, rr in (('hit', r), ('miss', r / 20)):
        j = inv('ss_small_%s_%d' % (tag, n), ['--optix-only', '--sw', '2', '--sw-variant', '0'], n, rr, True)
        print(n, tag, 'software bad', j['sw_bad_vs_optix'], 'overflow', j['sw_overflow'], 'neighbours', j['optix_neighbours'], flush=True)
        if j['sw_bad_vs_optix'] or j['sw_overflow']: sys.exit('STOP software wrong on the small launch')
    for tag, rr in (('hit', r), ('miss', r / 20)):
        j = inv('ss_ttu_%s_%d' % (tag, n), ['--sw', '2', '--sw-variant', '100'], n, rr, True)
        print(n, tag, 'ours bad vs OptiX %d | software (coop) bad %d | unfinished %s | neighbours %s' % (j['bad_ours_vs_optix'], j['sw_bad_vs_optix'], j.get('unfinished'), j['optix_neighbours']), flush=True)
        if j['bad_ours_vs_optix'] or j['sw_bad_vs_optix'] or j.get('unfinished'): sys.exit('STOP small TTU launch')


def tune():
    """software variants 0..4 and block sizes, OptiX only launches (no TTU instruction), 11 warm launches, 2 processes per row, sizes 262,144 and 4M."""
    out = []
    for n in (262144, 4000000):
        for ps in (1, 2):
            for v, b in [(0, 128), (1, 128), (5, 128), (2, 128), (8, 128), (9, 128), (13, 128), (15, 128), (100, 128), (0, 64), (8, 64)][::(1 if ps == 1 else -1)]:
                K3.warm(); j = inv('ss_tune_%d_v%d_b%d_p%d' % (n, v, b, ps), ['--optix-only', '--sw', '11', '--sw-variant', str(v), '--sw-block', str(b)], n)
                if j['sw_bad_vs_optix'] or j['sw_overflow']: sys.exit('STOP wrong v%d' % v)
                out.append(dict(n=n, variant=v, block=b, proc=ps, sw_ms=j['sw_ms'])); print(n, 'variant', v, 'block', b, 'median %.5f ms' % med(j['sw_ms'][1:]), flush=True)
    json.dump(out, open('%s/ss_tune_%s.json' % (RAW, O.stamp()), 'x'))


def timing(vbest):
    """per size and process: (a) ours + OptiX + software variant 0, (b) ours + OptiX + software variant vbest. 3 processes (alternating size order)."""
    out = []
    for ps in (1, 2, 3):
        for n in (SIZES if ps % 2 else SIZES[::-1]):
            for v in (0, vbest):
                K3.warm(); j = inv('ss_time_%d_v%d_p%d' % (n, v, ps), ['--repeat', '11', '--optix-repeat', '11', '--sw', '11', '--sw-variant', str(v)], n)
                if j['bad_ours_vs_optix'] or j['capped_queries'] or j['sw_bad_vs_optix'] or j['sw_overflow']: sys.exit('STOP wrong %d v%d: %s' % (n, v, {k: j.get(k) for k in ('bad_ours_vs_optix', 'bad_ours_vs_cpu', 'capped_queries', 'sw_bad_vs_optix', 'sw_overflow')}))
                r = dict(pass_=ps, n=n, variant=v, queries=j['queries'], ttu_ms=j['ttu_ms'], optix_ms=j['optix_ms'], sw_ms=j['sw_ms'], sw_nodes=j['sw_nodes_per_query'], sw_cands=j['sw_candidates_per_query'], optix_cands=j['optix_candidates'] / j['queries'], neighbours=j['optix_neighbours'] / j['queries'], gas_bytes=j.get('gas_size'), sessions=j.get('sessions_per_query'))
                out.append(r)
                print('pass %d N %d v%d exact | ours %.5f OptiX %.5f software %.5f ms | cand/q sw %.2f OptiX %.2f, neighbours/q %.2f' % (ps, n, v, med(r['ttu_ms'][1:]), med(r['optix_ms'][1:]), med(r['sw_ms'][1:]), r['sw_cands'], r['optix_cands'], r['neighbours']), flush=True)
    json.dump(out, open('%s/ss_time_%s.json' % (RAW, O.stamp()), 'x'))


def power(vbest, secs=6):
    """sustained windows, each loop alone in its own process (as SwHw_1 power): ours + clear, software + same clear, software without clear, the clear alone; NVML power samples integrated."""
    out = []
    for n in SIZES:
        nq = 262144
        for who in (('ours', 'software', 'software_nomemset', 'memset_only') if n == 262144 else ('ours', 'software', 'software_nomemset')) * 2:   # the clear (71 MB at every size) is measured alone once
            idle = sampler.idle(4.0); K3.warm()
            extra = {'ours': ['--repeat', '3', '--sustain', str(secs)], 'software': ['--optix-only', '--sw', '3', '--sw-sustain', str(secs)], 'software_nomemset': ['--optix-only', '--sw', '3', '--sw-sustain', str(secs), '--sw-nomemset'],
                     'memset_only': ['--optix-only', '--sw', '3', '--memset-sustain', str(secs)]}[who] + ['--sw-variant', str(vbest)]
            with sampler.Sampler() as S:
                j = inv('ss_pow_%s_%d' % (who, n), extra, n)
            if who == 'ours': t0, t1, nl = j['sustain_t0'], j['sustain_t1'], j['sustain_launches']
            elif who == 'memset_only': t0, t1, nl = j['memset_t0'], j['memset_t1'], j['memset_launches']
            else: t0, t1, nl = j['sw_sustain_t0'], j['sw_sustain_t1'], j['sw_sustain_launches']
            if who == 'ours' and j['bad_ours_vs_optix']: sys.exit('STOP ours wrong')
            if who != 'ours' and j['sw_bad_vs_optix']: sys.exit('STOP software wrong')
            e = S.energy(t0, t1); c, p, u = S.window(t0, t1)
            row = dict(who=who, n=n, variant=vbest, queries=nq, launches=nl, window_s=t1 - t0, ms_per_launch_loop=(t1 - t0) / nl * 1000, mean_W=(e or 0) / 1000 / (t1 - t0), clock_median=st.median(c), clock_min=min(c), clock_max=max(c),
                       idle_W=idle, gross_uJ_per_query=(e or 0) * 1e3 / (nl * nq), net_uJ_per_query=((e or 0) / 1000 - idle * (t1 - t0)) * 1e6 / (nl * nq))
            out.append(row); print(json.dumps(row), flush=True)
    json.dump(out, open('%s/ss_power_%s.json' % (RAW, O.stamp()), 'x'), indent=1)


def report():
    rows = []
    for fn in sorted(glob.glob(RAW + '/ss_time_2026*.json')): rows += json.load(open(fn))
    for n in SIZES:
        for v in sorted({r['variant'] for r in rows}):
            R = [r for r in rows if r['n'] == n and r['variant'] == v]
            if not R: continue
            t, s_, o = [med(r['ttu_ms'][1:]) for r in R], [med(r['sw_ms'][1:]) for r in R], [med(r['optix_ms'][1:]) for r in R]
            print('N %9d v%d: ours %.5f software %.5f OptiX %.5f ms | software / ours %.2f (%s) | processes %d' % (n, v, med(t), med(s_), med(o), med(s_) / med(t), ' '.join('%.2f' % (a / b) for a, b in zip(s_, t)), len(R)))


if __name__ == '__main__':
    f = sys.argv[1]
    {'setup': setup, 'build': build, 'gate': gate, 'small': lambda: small(sys.argv[2]), 'tune': tune, 'time': lambda: timing(int(sys.argv[2])), 'power': lambda: power(int(sys.argv[2])), 'report': report}[f]()
