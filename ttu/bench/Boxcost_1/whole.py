"""Part B (model/boxcost/predictions.md): the rehosted search (F547 kernel, own encoder) on uniform 1M at v3's three radii, all SMs. Reuses Adapt_1's build, stage cases and gate.
    whole.py data | build | gate | exact | time | counts | fit        raw under /dev/shm/boxcost/rawB
Porto is not run: at r99 its queries need up to 2,314 sessions and the checked loop is bounded at 1,000."""
import glob, importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('adapt', os.path.join(HERE, '..', 'Adapt_1', 'run.py')); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
sp2 = importlib.util.spec_from_file_location('box', os.path.join(HERE, 'run.py')); B = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(B)
TOP = '/dev/shm/boxcost/B'; RAW = '/dev/shm/boxcost/rawB'
A.TOP = A.O.TOP = TOP; A.RAW = A.O.RAW = RAW; A.SETS = ('u5', 'u50', 'u128'); A.ORDERS = ('rand', 'mort'); A.BASE = ('quad',)
KS = dict(u5=5, u50=50, u128=128); NB = 1024


def args(name, order):
    i = A.info()[name]
    return ['--load-pts', i['pts'], '--load-q', '%s/q_%s.csv' % (TOP, order), '--r', repr(i['r']), '--warps', '8', '--blocks', str(NB), '--nocpu']


A.args = args


def data():
    from scipy.spatial import cKDTree
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + A.O.RE, '-o', TOP + '/rtnn_host', A.O.RE + '/rtnn_host.cu', '-lcuda'], check=True, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + A.O.RE, '-o', TOP + '/rtnn_dev.ptx', A.O.RE + '/rtnn_dev.cu'], check=True, capture_output=True)
    open(TOP + '/words.txt', 'w').write(' '.join(B.T2.words_of('none')) + '\n')
    P = np.fromfile('/dev/shm/boxcost/uni1m.f32', np.float32).reshape(-1, 3)
    A.O.save('pts.csv', P)
    Q = P[np.random.default_rng(15).choice(len(P), 256 * NB, replace=False)]
    A.O.save('q_rand.csv', Q); A.O.save('q_mort.csv', Q[B.morton(Q)]); Q.tofile(TOP + '/q.f32')
    tree = cKDTree(P.astype(np.float64)); inf = {}
    for n, K in KS.items():
        r = B.radius('uni1m', K); c = tree.query_ball_point(Q.astype(np.float64), r, return_length=True, workers=16); mx = int(c.max())
        inf[n] = dict(pts=TOP + '/pts.csv', r=r, mean=float(c.mean()), max=mx, cap=64 if mx <= 64 else (mx + 16 + 255) // 256 * 256, pick=dict(build='quad'))
        print(n, inf[n])
    json.dump(inf, open(TOP + '/info.json', 'w'), indent=1)


def exact():
    for name, (variant, cap) in A.builds().items():
        for k, a in (A.SMALL.items() if cap == 64 else [('one', A.SMALL['one'])]):
            j = A.O.invoke(A.binp(name, 1), 'chk_%s_%s' % (name, k), ['--mode', 'real', '--stats-only'] + A.hopts(variant, cap) + a)
            if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu']: sys.exit('STOP wrong')
            print('small', name, k, 'exact', flush=True)


def timing():
    for n in A.SETS:
        v = A.build_name('quad', n); cap = A.caps()[n]
        for o in A.ORDERS:
            clk = subprocess.Popen(['nvidia-smi', '-i', '1', '--query-gpu=clocks.sm,utilization.gpu', '--format=csv,noheader,nounits', '-lms', '20'], stdout=subprocess.PIPE, text=True)
            try:
                j = A.O.invoke(A.binp(v, 1), 'time_%s_%s' % (n, o), ['--mode', 'real', '--stats-only', '--repeat', '30', '--optix-repeat', '11'] + A.hopts('quad', cap) + args(n, o))
            finally:
                clk.terminate(); out = clk.communicate(timeout=10)[0]
            if j['bad_ours_vs_optix'] or j['capped_queries'] or j['unfinished']: sys.exit('STOP wrong %s' % {k: j[k] for k in ('bad_ours_vs_optix', 'capped_queries', 'unfinished')})
            busy = [int(l.split(',')[0]) for l in out.split('\n') if l.strip() and int(l.split(',')[1]) > 0]
            json.dump(dict(set=n, order=o, ms=j['ttu_ms'], optix_ms=j['optix_ms'], clocks=busy, sessions=j['mean_sessions']), open('%s/t_%s_%s_%s.json' % (RAW, n, o, A.O.stamp()), 'x'))
            print(n, o, 'ms %.4f sessions %.1f busy clock median %s' % (st.median(j['ttu_ms'][1:]), j['mean_sessions'], st.median(busy) if busy else None), flush=True)


def counts():
    """Node and leaf slot counts of the queries in this kernel's own GAS."""
    subprocess.run(['g++', '-O2', '-fopenmp', '-o', TOP + '/walk', A.ROOT + '/model/v3/walk.cpp'], check=True)
    res = {}
    for n in A.SETS:
        A.O.ENV['RTNN_NO_GAS'] = ''
        A.O.invoke(A.binp(A.build_name('quad', n), 0), 'gas_%s' % n, ['--mode', 'real', '--stats-only', '--optix-only'] + A.hopts('quad', A.caps()[n]) + args(n, 'rand'))
        A.O.ENV['RTNN_NO_GAS'] = '1'
        g = sorted(glob.glob('%s/gas_gas_%s_*.bin' % (RAW, n)))[-1]
        o = subprocess.run([TOP + '/walk', g, TOP + '/q.f32'], capture_output=True, text=True, check=True).stdout.split('\n')
        c = np.array([l.split() for l in o[1:] if l], np.int64).mean(0); os.remove(g)
        res[n] = dict(n=float(c[0]), l=float(c[1]), q=float(c[2])); print(n, res[n])
    json.dump(res, open('%s/counts_%s.json' % (RAW, A.O.stamp()), 'x'))


def fit():
    C = json.load(open(sorted(glob.glob(RAW + '/counts_*.json'))[-1]))
    out = []
    for n in A.SETS:
        for o in A.ORDERS:
            t = json.load(open(sorted(glob.glob('%s/t_%s_%s_*.json' % (RAW, n, o)))[-1])); c = C[n]
            ms = st.median(t['ms'][1:]); clk = st.median(t['clocks']) * 1e6
            per = ms * 1e-3 * clk * 128 / (256 * NB) / (c['n'] + c['l'])
            out.append(dict(set=n, order=o, ms=ms, clock_mhz=clk / 1e6, n=c['n'], l=c['l'], q=c['q'], cyc_per_box=per, optix_ms=st.median(t['optix_ms'][1:])))
            print('%-5s %s %.4f ms at %d MHz  n %.1f l %.1f q %.1f  cycles per box entered per SM %.2f' % (n, o, ms, clk / 1e6, c['n'], c['l'], c['q'], per))
    json.dump(out, open('%s/fitB_%s.json' % (RAW, A.O.stamp()), 'x'), indent=1)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    dict(data=data, build=A.build, gate=A.gate, exact=exact, time=timing, counts=counts, fit=fit)[sys.argv[1]]()
