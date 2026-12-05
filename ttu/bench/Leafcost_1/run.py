"""Leaf slot cost (predictions model/next3/predictions.md): the rehosted search (as Boxcost_1/whole.py) on trees where only a fraction of the leaf slot boxes is in reach.
    run.py data | build | gate | exact | time | counts | fit        raw under /dev/shm/leafcost/raw. TTU runs only through the Adapt_1 wrappers and the stage gate."""
import glob, importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('whole', os.path.join(HERE, '..', 'Boxcost_1', 'whole.py')); W = importlib.util.module_from_spec(sp); sp.loader.exec_module(W)
A, B = W.A, W.B
TOP = '/dev/shm/leafcost'; RAW = TOP + '/raw'
A.TOP = A.O.TOP = W.TOP = TOP; A.RAW = A.O.RAW = W.RAW = RAW
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)


def keep(f):
    A.O.ENV['RTNN_LEAF_KEEP'] = repr(f)


def exact():
    for f in FRACS:
        keep(f)
        # small cases first. An edited tree (f < 1) differs from the CPU brute force by construction: the reference is OptiX on the same tree; f = 1 also against the CPU
        for name, (variant, cap) in A.builds().items():
            for k, a in (A.SMALL.items() if cap == 64 else [('one', A.SMALL['one'])]):
                j = A.O.invoke(A.binp(name, 1), 'chk_%s_%s_%g' % (name, k, f), ['--mode', 'real', '--stats-only'] + A.hopts(variant, cap) + a + ([] if f == 1.0 else ['--nocpu']))
                if j['bad_ours_vs_optix'] or j['unfinished'] or (f == 1.0 and j['bad_ours_vs_cpu']):
                    sys.exit('STOP wrong %s %s keep %g %s' % (name, k, f, j))
            print('small', name, 'keep', f, 'agrees', flush=True)
        for n in A.SETS:
            v = A.build_name('quad', n); cap = A.caps()[n]
            for o in A.ORDERS:
                j = A.O.invoke(A.binp(v, 1), 'full_%s_%s_%g' % (n, o, f), ['--mode', 'real', '--stats-only'] + A.hopts('quad', cap) + W.args(n, o))
                if j['bad_ours_vs_optix'] or j['capped_queries'] or j['unfinished']:
                    sys.exit('STOP %s %s %g' % (n, o, f))
                print('FULL %s %s keep %g exact, mean neighbours %.2f sessions %.2f' % (n, o, f, j['mean_neighbours'], j['mean_sessions']), flush=True)


def timing():
    for rep in range(2):
        for n in A.SETS:
            v = A.build_name('quad', n); cap = A.caps()[n]
            for o in A.ORDERS:
                for f in FRACS:
                    keep(f)
                    clk = subprocess.Popen(['nvidia-smi', '-i', '1', '--query-gpu=clocks.sm,utilization.gpu', '--format=csv,noheader,nounits', '-lms', '20'], stdout=subprocess.PIPE, text=True)
                    try:
                        j = A.O.invoke(A.binp(v, 1), 'time_%s_%s_%g_r%d' % (n, o, f, rep), ['--mode', 'real', '--stats-only', '--repeat', '20'] + A.hopts('quad', cap) + W.args(n, o))
                    finally:
                        clk.terminate(); out = clk.communicate(timeout=10)[0]
                    if j['bad_ours_vs_optix'] or j['capped_queries'] or j['unfinished']:
                        sys.exit('STOP wrong')
                    busy = [int(l.split(',')[0]) for l in out.split('\n') if l.strip() and int(l.split(',')[1]) > 0]
                    json.dump(dict(set=n, order=o, f=f, rep=rep, ms=j['ttu_ms'], clocks=busy, sessions=j['mean_sessions'], neighbours=j['mean_neighbours']),
                              open('%s/t_%s_%s_%g_r%d_%s.json' % (RAW, n, o, f, rep, A.O.stamp()), 'x'))
                    print(n, o, f, 'ms %.4f sessions %.2f clock %s' % (st.median(j['ttu_ms'][1:]), j['mean_sessions'], st.median(busy) if busy else None), flush=True)


def counts():
    res = {}
    subprocess.run(['g++', '-O2', '-fopenmp', '-o', TOP + '/walk', A.ROOT + '/model/v3/walk.cpp'], check=True)
    for n in A.SETS:
        for f in FRACS:
            keep(f)
            A.O.ENV['RTNN_NO_GAS'] = ''
            A.O.invoke(A.binp(A.build_name('quad', n), 0), 'gas_%s_%g' % (n, f), ['--mode', 'real', '--stats-only', '--optix-only'] + A.hopts('quad', A.caps()[n]) + W.args(n, 'rand'))
            A.O.ENV['RTNN_NO_GAS'] = '1'
            g = sorted(glob.glob('%s/gas_gas_%s_%g_*.bin' % (RAW, n, f)))[-1]
            o = subprocess.run([TOP + '/walk', g, TOP + '/q.f32'], capture_output=True, text=True, check=True).stdout.split('\n')
            c = np.array([l.split() for l in o[1:] if l], np.int64).mean(0); os.remove(g)
            res['%s_%g' % (n, f)] = dict(n=float(c[0]), l=float(c[1]), q=float(c[2])); print(n, f, res['%s_%g' % (n, f)], flush=True)
    json.dump(res, open('%s/counts_%s.json' % (RAW, A.O.stamp()), 'x'))


def fit():
    C = json.load(open(sorted(glob.glob(RAW + '/counts_*.json'))[-1])); out = []
    for n in A.SETS:
        for o in A.ORDERS:
            L = []; Y = []; N = []
            for f in FRACS:
                ts = [json.load(open(x)) for x in sorted(glob.glob('%s/t_%s_%s_%g_r*.json' % (RAW, n, o, f)))]
                ms = st.median(v for t in ts for v in t['ms'][1:]); clk = st.median(v for t in ts for v in t['clocks']) * 1e6
                Y.append(ms * 1e-3 * clk * 128 / (256 * W.NB)); L.append(C['%s_%g' % (n, f)]['l']); N.append(C['%s_%g' % (n, f)]['n'])
            slope, icpt = np.polyfit(L, Y, 1); dev = max(abs(y / (slope * l + icpt) - 1) for l, y in zip(L, Y))
            r = dict(set=n, order=o, leaf=L, cyc_per_query=Y, nodes=N, slope=float(slope), intercept=float(icpt), worst_dev=float(dev), icpt_per_node=float(icpt / N[0]))
            out.append(r)
            print('%-5s %s leaf slots %s | cycles per query per SM %s | slope %.2f cycles per leaf slot, intercept %.0f (%.2f per node), worst point %.0f%% off the line' % (n, o, ['%.0f' % x for x in L], ['%.0f' % x for x in Y], slope, icpt, icpt / N[0], 100 * dev))
    json.dump(out, open('%s/fit_%s.json' % (RAW, A.O.stamp()), 'x'), indent=1)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    dict(data=W.data, build=A.build, gate=A.gate, exact=exact, time=timing, counts=counts, fit=fit)[sys.argv[1]]()
