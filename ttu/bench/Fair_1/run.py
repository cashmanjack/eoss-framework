"""Fair baselines and the kernel choice from a GPU sample (predictions: model/predictions_fair.md). GPU 1. Raw on local scratch. Data, builds and gate reuse Adapt_1.

    /usr/bin/python3 run.py data | order | build | gate | sample | time | rtnn | report
"""
import glob, importlib.util, json, os, re, shutil, statistics as st, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('adapt', os.path.join(HERE, '..', 'Adapt_1', 'run.py')); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
O = A.O
A.TOP = O.TOP = TOP = '/dev/shm/fair'; A.RAW = O.RAW = RAW = '/local/scratch/a/cashman3/raw/fair'
REF = {'pay': ['-DNOCOUNT', '-DPAYCOUNT'], 'mem': ['-DNOCOUNT'], 'count': []}
PTX = {'pay': 'rtnn_dev_pay.ptx', 'mem': 'rtnn_dev_mem.ptx', 'count': 'rtnn_dev.ptx'}
RTNNS = {'instr': A.RTNN, 'plain': sorted(glob.glob('/local/scratch/a/cashman3/thirdparty/pw/rebuild/rtnn_rt_ev_*/bin/optixNSearch'))[-1]}


def data():
    A.data()
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    for k in ('pay', 'mem'):
        subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + O.RE, '-o', '%s/%s' % (TOP, PTX[k]), O.RE + '/rtnn_dev.cu'] + REF[k], check=True, env=O.ENV, capture_output=True)
    print('reference modules built')


def sample():
    """One OptiX launch of 1,024 queries (a stage 0 build, --optix-only: no traversal unit code of ours runs)."""
    for rep in range(3):
        for n in A.SETS:
            for o in A.ORDERS:
                j = O.invoke(TOP + '/sched_s0', 'sample_%s_%s_r%d' % (n, o, rep), ['--mode', 'real', '--stats-only', '--optix-only', '--sample', '1024'] + A.args(n, o))
                s = j['sample']; cpu = A.info()[n]['pick']
                print('SAMPLE %-8s %-5s %d S %.3f -> %-5s (CPU rule S %.3f -> %s) first %.4f ms later %.4f ms whole %.4f ms' % (n, o, rep, s['S'], s['build'], cpu['S'], cpu['build'], s['launch_ms'][0], st.median(s['launch_ms'][1:]), s['choice_wall_ms']), flush=True)


def timing():
    """Every neighbor stored everywhere (cap builds). References and our kernel in one process on one GAS; each process also checks that all neighbor sets agree."""
    for rep in range(3):
        for n in A.SETS:
            for o in A.ORDERS:
                for v, ref in (('sched', 'pay'), ('sched', 'mem'), ('sched', 'count'), ('quad', 'pay')):
                    cap = A.caps()[n]
                    j = O.invoke(A.binp(A.build_name(v, n), 1), 'time_%s_%s_%s_%s_r%d' % (v, ref, n, o, rep), ['--mode', 'real', '--stats-only', '--repeat', '7', '--optix-repeat', '11', '--ptx', PTX[ref]] + A.hopts(v, cap) + A.args(n, o))
                    if j['bad_ours_vs_optix'] or j['capped_queries'] or j['unfinished']: sys.exit('STOP wrong %s %s %s %s %s' % (n, o, v, ref, j))
                    print('TIME %-8s %-5s %-5s %-5s %d ttu %.5f (first %.5f) optix %.5f (first %.5f) cands %d' % (n, o, v, ref, rep, st.median(j['ttu_ms'][1:]), j['ttu_ms'][0], st.median(j['optix_ms'][1:]), j['optix_ms'][0], j['optix_candidates']), flush=True)


def launch_order(cmd, env, nq):
    d = tempfile.mkdtemp(prefix='fair_dump_', dir='/dev/shm'); p = None
    try:   # our own process, stopped through its handle once the launch order file is complete
        p = subprocess.Popen(cmd, cwd=os.path.dirname(cmd[0]), env=dict(env, RTNN_DUMP=d), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        f = d + '/rays0.bin'; t0 = time.time()
        while time.time() - t0 < 300 and p.poll() is None and not (os.path.exists(f) and os.path.getsize(f) >= nq * 32):
            time.sleep(0.2)
        time.sleep(0.5); p.kill(); p.wait()
        return np.fromfile(f, np.float32).reshape(-1, 8)[:, :3]
    finally:
        if p is not None and p.poll() is None: p.kill(); p.wait()
        shutil.rmtree(d, ignore_errors=True)


def rtnn():
    bc, B, env = A.rtnn_env()
    B.WARM_BIN = TOP + '/warm'
    if not os.path.exists(B.WARM_BIN):
        subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', B.WARM_BIN, os.path.join(A.ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)
    out = {}
    for n in A.SETS:
        i = A.info()[n]; k = max(i['max'] + 16, 64)
        load = lambda f: np.loadtxt(f, delimiter=',', dtype=np.float64).astype(np.float32)
        B.idle_check()
        base = A.rtnn_cmd(n, A.qfile(n), k)
        Q = load(A.qfile(n))
        kept = launch_order(base + ['-qs', '0', '-ps', '0'], env, len(Q))
        if not np.array_equal(kept, Q): sys.exit('STOP: RTNN with -qs 0 does not launch in file order (%s)' % n)
        srt = launch_order(base, env, len(Q))
        if not np.array_equal(srt, load('%s/q_%s_rsort.csv' % (TOP, n))): print('NOTE %s: sorted launch order differs between two RTNN runs' % n)
        txt = bc.run_full(B, base, os.path.dirname(A.RTNN), env, 300)
        cr = re.search(r'Calculated cellRadiusRatio: ([0-9.]+)', txt['stdout'] + txt['stderr'])[1]
        print('%-8s file order confirmed with -qs 0; cellRadiusRatio %s' % (n, cr), flush=True)
        for o, flags in (('file', ['-qs', '0', '-ps', '0']), ('rsort', [])):
            for which, exe in RTNNS.items():
                cmd = [exe] + base[1:] + flags + (['-ac', '0', '-cr', cr] if which == 'plain' and o == 'rsort' else [])
                runs = []
                for _ in range(5):
                    x = bc.run_full(B, cmd, os.path.dirname(exe), env, 300)
                    t = x.pop('stdout') + x['stderr']
                    m = re.search(r'KERNEL queries \d+ ms ([0-9.]+)', t)
                    if x['rc'] or not m: sys.exit('STOP rtnn %s' % t[-2000:])
                    runs.append(dict(kernel_ms=float(m[1]), full_clock=x['clock']['full_clock']))
                used = [y['kernel_ms'] for y in runs if y['full_clock']]
                out['%s|%s|%s' % (n, o, which)] = dict(k=k, runs=runs, cmd=cmd)
                print('RTNN %-8s %-5s %-5s K %-4d launch %.4f ms (%d of 5 at full clock; all 5: %.4f)' % (n, o, which, k, st.median(used) if used else float('nan'), len(used), st.median([y['kernel_ms'] for y in runs])), flush=True)
    json.dump(out, open('%s/rtnn_%s.json' % (RAW, O.stamp()), 'x'))


def report():
    def med(pat, key):
        v = [st.median(json.load(open(f))[key][1:]) for f in glob.glob('%s/%s' % (RAW, pat))]
        assert len(v) == 3, (pat, len(v))
        return st.median(v)
    rt = json.load(open(sorted(glob.glob(RAW + '/rtnn_*.json'))[-1]))
    print('| input, order | step 1 | step 2 | ref payload | ref memory | ref counting | RTNN plain | RTNN instr | RTNN/ref | ref/step1 | step1/step2 | RTNN/chosen |')
    for n in A.SETS:
        pick = A.info()[n]['pick']['build']
        for o in A.ORDERS:
            tag = lambda v, r: 'time_%s_%s_%s_%s_r[0-9]_2*.json' % (v, r, n, o)
            s1, s2 = med(tag('sched', 'pay'), 'ttu_ms'), med(tag('quad', 'pay'), 'ttu_ms')
            rp, rm, rc = (med(tag('sched', r), 'optix_ms') for r in ('pay', 'mem', 'count'))
            R = {}
            for w in RTNNS:
                x = rt['%s|%s|%s' % (n, o, w)]['runs']; used = [y['kernel_ms'] for y in x if y['full_clock']]
                R[w] = (st.median(used or [y['kernel_ms'] for y in x]), len(used))
            ch = s2 if pick == 'quad' else s1
            print('| %s, %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f (%d/5) | %.3f (%d/5) | %.2f | %.2f | %.2f | %.2f |' % (n, o, s1, s2, rp, rm, rc, R['plain'][0], R['plain'][1], R['instr'][0], R['instr'][1], R['plain'][0] / rp, rp / s1, s1 / s2, R['plain'][0] / ch))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'order': A.order, 'build': A.build, 'gate': A.gate, 'exact': A.exact, 'sample': sample, 'time': timing, 'rtnn': rtnn, 'report': report}[sys.argv[1]]()
