"""Why the step 1 rehosted search beats our own OptiX program on clustered data (predictions: model/gap/predictions.md). GPU 1.
Raw files go to /dev/shm/rgap/raw (copy them to private storage afterwards). Reuses ttu/bench/Adapt_1 (inputs, builds, stage gate).

    run.py data | build | gate | exact | time | counts | nodes | ncu | layout
"""
import csv, glob, importlib.util, json, os, shutil, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sp = importlib.util.spec_from_file_location('adapt', os.path.join(HERE, '..', 'Adapt_1', 'run.py')); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
O = A.O
TOP = A.TOP = O.TOP = '/dev/shm/rgap'; RAW = A.RAW = O.RAW = TOP + '/raw'
A.SETS = SETS = ('uniform', 'porto', 'gowalla'); A.ORDERS = ('file',); A.BASE = ('sched',)
A.SOURCES = {'porto': '/dev/shm/boxcost/porto1m.csv', 'gowalla': '/dev/shm/rtnnset_data/gowalla.csv'}
O.ENV['TMPDIR'] = TOP + '/tmp'   # ncu's lock file in /tmp belongs to another user
REPS = 5
PAY = ['--ptx', 'rtnn_dev_pay.ptx']
METRICS = ['gpc__cycles_elapsed.max', 'smsp__inst_executed.sum', 'smsp__thread_inst_executed.sum', 'l1tex__t_requests.sum', 'l1tex__t_sectors.sum', 'l1tex__t_sectors_lookup_miss.sum',
           'lts__t_sectors.sum', 'lts__t_sectors_srcunit_l1.sum', 'lts__t_sectors_srcunit_tex.sum', 'lts__t_sectors_op_read.sum', 'lts__t_sectors_op_write.sum', 'lts__t_sectors_lookup_miss.sum',
           'dram__bytes_read.sum', 'dram__bytes_write.sum']


def expect(name, cap_max):
    """Triton's recorded largest neighbor counts (results_adapt.md): the inputs are the same only if these are reproduced."""
    return {'porto': (340, 2481), 'gowalla': (835, 1711)}.get(name, cap_max)


def build_name(n):
    return A.build_name('sched', n)


def h(n):
    return ['--mode', 'real', '--stats-only'] + A.hopts('sched', A.caps()[n]) + A.args(n, 'file')


def warm():
    w = subprocess.run([TOP + '/warm', '2000'], env=dict(O.ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1'), capture_output=True, text=True, timeout=30)
    if w.returncode: sys.exit('warm failed ' + w.stderr[-300:])


def data():
    os.makedirs(TOP + '/tmp', exist_ok=True)
    A.data()
    i = A.info()
    for n in ('porto', 'gowalla'):
        if (i[n]['max'], i[n]['over64']) != expect(n, None): sys.exit('STOP: %s is not triton\'s input' % n)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', '-I' + os.path.expanduser('~/optix_sdk/include'), '-I' + O.RE, '-o', TOP + '/rtnn_dev_pay.ptx', O.RE + '/rtnn_dev.cu', '-DNOCOUNT', '-DPAYCOUNT'], check=True, env=O.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', os.path.join(ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=O.ENV, capture_output=True)


def good(j, what):
    if j['bad_ours_vs_optix'] or j['bad_ours_vs_cpu'] or j['capped_queries'] or j['unfinished']: sys.exit('STOP wrong %s' % what)


def timing(tag='', args=h):
    for rep in range(REPS):
        for n in SETS:
            warm()
            j = O.invoke(A.binp(build_name(n), 1), 'time%s_%s_r%d' % (tag, n, rep), args(n) + ['--repeat', '9', '--optix-repeat', '11'] + PAY)
            good(j, n)
            o, u = st.median(j['optix_ms'][1:]), st.median(j['ttu_ms'][1:])
            print('TIME%s %-8s %d ours %.4f optix %.4f ratio %.3f' % (tag, n, rep, u, o, o / u), flush=True)


def counts():
    for n in SETS:
        j = O.invoke(A.binp(build_name(n), 1), 'count_%s' % n, h(n)); good(j, n)
        q = j['checked']
        print('COUNT %-8s queries %d candidates/query %.2f neighbors/query %.2f sessions/query %.3f (max %d) lane efficiency %.3f' % (n, q, j['optix_candidates'] / q, j['optix_neighbours'] / q, j['mean_sessions'], j['sessions_max'], j['lane_efficiency']), flush=True)


def queries(n):
    i = A.info()[n]
    f = i['pts'] if n == 'uniform' else '%s/q_%s_file.csv' % (TOP, n)
    return np.loadtxt(f, delimiter=',', dtype=np.float64).astype(np.float32)[:i['q']]


def nodes():
    """CPU walk (model/v3/walk.cpp) of the GAS both programs traverse."""
    walk = TOP + '/walk'
    subprocess.run(['g++', '-O3', '-fopenmp', '-o', walk, os.path.join(ROOT, 'model', 'v3', 'walk.cpp')], check=True)
    out = {}
    for n in SETS:
        env = O.ENV.pop('RTNN_NO_GAS')
        try: O.invoke(A.binp(build_name(n), 1), 'gasrun_%s' % n, h(n))
        finally: O.ENV['RTNN_NO_GAS'] = env
        g = sorted(glob.glob('%s/gas_gasrun_%s_*.bin' % (RAW, n)))[-1]
        qf = '%s/q_%s.f32' % (TOP, n); queries(n).tofile(qf)
        r = subprocess.run([walk, g, qf], capture_output=True, text=True, check=True).stdout.split('\n')
        a = np.array([l.split() for l in r[1:] if l], np.int64)
        out[n] = dict(tree_nodes=int(r[0].split()[0]), nodes=float(a[:, 0].mean()), leaf_slots=float(a[:, 1].mean()), slot_prims=float(a[:, 2].mean()), gas_bytes=os.path.getsize(g))
        os.remove(g); os.remove(qf)
        print('NODES', n, json.dumps(out[n]), flush=True)
    json.dump(out, open('%s/nodes_%s.json' % (RAW, O.stamp()), 'x'), indent=1)


def perquery():
    """Per query candidate counts (CPU walk of the shared tree) kept for the tail tests."""
    walk = TOP + '/walk'
    for n in SETS:
        env = O.ENV.pop('RTNN_NO_GAS')
        try: O.invoke(A.binp(build_name(n), 1), 'gasrun2_%s' % n, h(n))
        finally: O.ENV['RTNN_NO_GAS'] = env
        g = sorted(glob.glob('%s/gas_gasrun2_%s_*.bin' % (RAW, n)))[-1]
        qf = '%s/q_%s.f32' % (TOP, n); queries(n).tofile(qf)
        r = subprocess.run([walk, g, qf], capture_output=True, text=True, check=True).stdout.split('\n')
        a = np.array([l.split() for l in r[1:] if l], np.int64)
        np.save('%s/walk_%s.npy' % (TOP, n), a); os.remove(g); os.remove(qf)
        q = a[:, 2].reshape(-1, 32); w = q.max(1)
        print('PERQUERY %-8s warps %d: largest candidates per query: median warp %d, p99 %d, max %d (warp %d); mean of warp max / mean candidates %.2f' % (n, len(w), np.median(w), np.percentile(w, 99), w.max(), w.argmax(), w.mean() / q.mean()), flush=True)


def tail():
    """T1 to T4: the heaviest warp alone; the query list once and twice."""
    i = A.info()
    def args(n, qfile, nq):
        return ['--mode', 'real', '--stats-only'] + A.hopts('sched', A.caps()[n]) + ['--load-pts', i[n]['pts'], '--load-q', qfile, '--r', repr(i[n]['r'] if n != 'uniform' else float(np.float32(0.021))),
                '--warps', '1' if nq == 32 else '8', '--blocks', '1' if nq == 32 else str(nq // 256), '--nocpu']
    for n in SETS:
        Q = queries(n); w = int(np.load('%s/walk_%s.npy' % (TOP, n))[:, 2].reshape(-1, 32).max(1).argmax())
        O.save('q_%s_heavy.csv' % n, Q[32 * w:32 * w + 32]); O.save('q_%s_x1.csv' % n, Q); O.save('q_%s_x2.csv' % n, np.concatenate([Q, Q]))
        for tag, nq in (('heavy', 32), ('x1', len(Q)), ('x2', 2 * len(Q))):
            res = []
            for rep in range(3):
                warm()
                j = O.invoke(A.binp(build_name(n), 1), 'tail_%s_%s_r%d' % (tag, n, rep), args(n, '%s/q_%s_%s.csv' % (TOP, n, tag), nq) + ['--repeat', '9', '--optix-repeat', '11', '--prelaunch'] + PAY)
                good(j, (n, tag))
                res.append((st.median(j['ttu_ms'][1:]), st.median(j['optix_ms'][1:])))
            u, o = (st.median(v) for v in zip(*res))
            print('TAIL %-8s %-6s queries %7d ours %.4f optix %.4f ratio %.3f' % (n, tag, nq, u, o, o / u), flush=True)


def qargs(n, qfile, nq):
    i = A.info()
    return ['--mode', 'real', '--stats-only'] + A.hopts('sched', A.caps()[n]) + ['--load-pts', i[n]['pts'], '--load-q', qfile, '--r', repr(i[n]['r'] if n != 'uniform' else float(np.float32(0.021))),
            '--warps', '1' if nq == 32 else '8', '--blocks', '1' if nq == 32 else str(nq // 256), '--nocpu']


def sweep():
    """U1 to U3: launch size."""
    for n, tags in (('uniform', (8192, 32768, 65536)), ('porto', (4 * 65536, 8 * 65536)), ('gowalla', (4 * 65536,))):
        Q = queries(n)
        for nq in tags:
            O.save('q_%s_%d.csv' % (n, nq), np.concatenate([Q] * (nq // len(Q) + 1))[:nq])
            res = []
            for rep in range(3):
                warm()
                j = O.invoke(A.binp(build_name(n), 1), 'sweep_%s_%d_r%d' % (n, nq, rep), qargs(n, '%s/q_%s_%d.csv' % (TOP, n, nq), nq) + ['--repeat', '5', '--optix-repeat', '6', '--prelaunch'] + PAY)
                good(j, (n, nq))
                res.append((st.median(j['ttu_ms'][1:]), st.median(j['optix_ms'][1:])))
            u, o = (st.median(v) for v in zip(*res))
            print('SWEEP %-8s queries %7d ours %.4f optix %.4f ratio %.3f' % (n, nq, u, o, o / u), flush=True)


def ncuheavy():
    """U4: Nsight Compute on the heaviest warp alone."""
    for n in SETS:
        for who, kern in (('ours', 'ttu_one'), ('optix', 'optixLaunch')):
            f = '%s/ncuheavy_%s_%s_%s.csv' % (RAW, who, n, O.stamp())
            warm()
            j = O.invoke(A.binp(build_name(n), 1), 'ncuheavyrun_%s_%s' % (who, n), qargs(n, '%s/q_%s_heavy.csv' % (TOP, n), 32) + ['--repeat', '3', '--optix-repeat', '2', '--ncu', ','.join(METRICS), '--ncu-out', f, '--ncu-kernel', kern] + PAY)
            good(j, n)
            r = [x for x in csv.reader(l for l in open(f) if l.startswith('"'))]
            v = {k: float(r[-1][c].replace(',', '')) for c, k in enumerate(r[0]) if k.endswith('.sum') or k == 'gpc__cycles_elapsed.max'}
            print('NCUHEAVY %-8s %-5s cycles %.0f warp_inst %.0f active %.2f l1_sectors %.0f l2_sectors %.0f | sessions mean %.1f max %d, candidates/query %.1f' % (n, who, v['gpc__cycles_elapsed.max'], v['smsp__inst_executed.sum'],
                  v['smsp__thread_inst_executed.sum'] / v['smsp__inst_executed.sum'], v['l1tex__t_sectors.sum'], v['lts__t_sectors.sum'], j['mean_sessions'], j['sessions_max'], j['optix_candidates'] / 32), flush=True)


UTIL = ['gpc__cycles_elapsed.max', 'sm__throughput.avg.pct_of_peak_sustained_elapsed', 'l1tex__throughput.avg.pct_of_peak_sustained_elapsed', 'lts__throughput.avg.pct_of_peak_sustained_elapsed',
        'dram__throughput.avg.pct_of_peak_sustained_elapsed', 'sm__warps_active.avg.pct_of_peak_sustained_elapsed', 'smsp__issue_active.avg.pct_of_peak_sustained_elapsed', 'sm__throughput.max.pct_of_peak_sustained_elapsed', 'l1tex__throughput.max.pct_of_peak_sustained_elapsed']


def ncuutil():
    """W1, W2."""
    for n, nq in (('uniform', 262144), ('porto', 524288), ('porto', 65536), ('gowalla', 262144)):
        Q = queries(n); qf = '%s/q_%s_u%d.csv' % (TOP, n, nq)
        O.save(os.path.basename(qf), np.concatenate([Q] * (nq // len(Q) + 1))[:nq])
        for who, kern in (('ours', 'ttu_one'), ('optix', 'optixLaunch')):
            f = '%s/ncuutil_%s_%s_%d_%s.csv' % (RAW, who, n, nq, O.stamp())
            warm()
            j = O.invoke(A.binp(build_name(n), 1), 'ncuutilrun_%s_%s_%d' % (who, n, nq), qargs(n, qf, nq) + ['--repeat', '3', '--optix-repeat', '2', '--ncu', ','.join(UTIL), '--ncu-out', f, '--ncu-kernel', kern] + PAY)
            good(j, n)
            r = [x for x in csv.reader(l for l in open(f) if l.startswith('"'))]
            v = {k: r[-1][c] for c, k in enumerate(r[0])}
            print('UTIL %-8s %7d %-5s ' % (n, nq, who) + ' '.join('%s=%s' % (k.replace('__', '_').replace('.pct_of_peak_sustained_elapsed', '%'), v[k]) for k in UTIL), flush=True)


def ncu():
    for n in SETS:
        for who, kern in (('ours', 'ttu_one'), ('optix', 'optixLaunch')):
            f = '%s/ncu_%s_%s_%s.csv' % (RAW, who, n, O.stamp())
            warm()
            j = O.invoke(A.binp(build_name(n), 1), 'ncurun_%s_%s' % (who, n), h(n) + ['--repeat', '3', '--optix-repeat', '2', '--ncu', ','.join(METRICS), '--ncu-out', f, '--ncu-kernel', kern] + PAY)
            good(j, n)
            print('NCU', who, n, f, flush=True)


def layout():
    """Control: the same points written in the tree's record order, queries unchanged, then timed like the base."""
    i = A.info()
    for n in SETS:
        j = json.load(open(sorted(glob.glob('%s/count_%s_2*.json' % (RAW, n)))[-1]))
        rec = np.array(j['rec_prim']); assert len(np.unique(rec)) == len(rec) == i[n]['n']
        P = np.loadtxt(i[n]['pts'], delimiter=',', dtype=np.float64).astype(np.float32)
        O.save('pts_%s_rec.csv' % n, P[rec]); O.save('q_%s_rec.csv' % n, queries(n))
    def args(n):
        return ['--mode', 'real', '--stats-only'] + A.hopts('sched', A.caps()[n]) + ['--load-pts', '%s/pts_%s_rec.csv' % (TOP, n), '--load-q', '%s/q_%s_rec.csv' % (TOP, n), '--r', repr(i[n]['r'] if n != 'uniform' else float(np.float32(0.021))), '--warps', '8', '--blocks', str(i[n]['q'] // 256), '--nocpu']
    for n in SETS:
        print('stage 0 (reordered)', n, O.invoke(A.binp(build_name(n), 0), 's0rec_%s' % n, ['--mode', 'inject'] + args(n)[2:] + ['--stats-only'])['checked'], flush=True)
    timing('_rec', args)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    {'data': data, 'build': A.build, 'gate': A.gate, 'exact': A.exact, 'time': timing, 'counts': counts, 'nodes': nodes, 'perquery': perquery, 'tail': tail, 'sweep': sweep, 'ncuheavy': ncuheavy, 'ncuutil': ncuutil, 'ncu': ncu, 'layout': layout}[sys.argv[1]]()
