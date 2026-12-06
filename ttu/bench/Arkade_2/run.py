"""Arkade_2 (predictions: model/predictions_arkade_rehost.md): Arkade's search (K 50, one fixed radius) rehosted on our checked radius search kernel (fix 3, cap 256) plus a plain CUDA top 50 kernel
(rtnn_host --topk 50), against Arkade itself (fixed build, DEVOUT=1) and the CPU kd tree. Uniform 100,000 points (2D, ark_a1e5.txt), 10,112 queries (the 10,000 queries + the first 112 points). RTX 6000 Ada, GPU 1.
Porto 1M is NOT run: at the blind rule's radius a query has 61,195 points within R on average (max 173,532), far above any stored candidate cap. Stage gate before stage 1; smallest launch first.

    run.py data | build | gate | first | exact | time          (/usr/bin/python3)"""
import importlib.util, json, os, re, statistics as st, subprocess, sys
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__))
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
O1 = load('occ1', os.path.join(HERE, '..', 'Occ_1', 'run.py'))
TOP = '/dev/shm/ark2'; RAW = '/local/scratch/a/cashman3/raw/ark2'; O1.TOP = TOP; O1.RAW = RAW
RE, S3, VENV, ENV = O1.RE, O1.S3, O1.VENV, O1.ENV
sys.path.insert(0, os.path.join(O1.ROOT, 'ttu', 'config')); import stagegate
K, CAP, NQ, WARPS, BLOCKS = 50, 256, 10112, 4, 79
SRC = os.path.expanduser('~/thirdparty/div1/data/ark_a1e5.txt'); ARK = os.path.expanduser('~/thirdparty/div1/ark/build_fixed')
FLAGS = ['--timing', '--fix', '3', '--cap', str(CAP)]   # fix 3 exists only as a timing build (F544)
HOST = ['--recpts', '--compact', '--cap', str(CAP)]


def r0_rule(tree, p):
    ids = np.random.default_rng(5).choice(len(p), 100, replace=False); d = tree.query(p[ids], k=5)[0][:, 1:]; return float(d[d > 0].min())


def info(): return json.load(open(TOP + '/info.json'))


def data():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    A = np.loadtxt(SRC, delimiter=',', dtype=np.float64); P, Q = A[:100000], np.vstack([A[100000:110000], A[:NQ - 10000]])
    tree = cKDTree(P); r = r0_rule(tree, P); kd = tree.query(Q[:10000], k=K)[0][:, -1]
    while (kd <= r).mean() < 0.99: r *= 2
    R = float(np.float32(r)); cnt = tree.query_ball_point(Q, R, return_length=True)
    with open(TOP + '/ark_u.txt', 'x') as f: f.write('\n'.join('%.7f,%.7f' % (x, y) for x, y in np.vstack([P, Q])) + '\n')
    np.savetxt(TOP + '/pts.csv', np.column_stack([P, np.zeros(len(P))]), fmt='%.7f', delimiter=',')
    np.savetxt(TOP + '/q.csv', np.column_stack([Q, np.zeros(len(Q))]), fmt='%.7f', delimiter=','); np.savetxt(TOP + '/q_w.csv', np.column_stack([Q[:32], np.zeros(32)]), fmt='%.7f', delimiter=',')
    far = np.column_stack([Q[:32], np.ones(32)]); np.savetxt(TOP + '/q_far.csv', far, fmt='%.7f', delimiter=',')
    json.dump(dict(R=R, in_radius_mean=float(cnt.mean()), in_radius_max=int(cnt.max()), under_K=int((cnt < K).sum()), nq=NQ), open(TOP + '/info.json', 'w'))
    print('radius %.9g, within R per query mean %.1f max %d, queries with fewer than %d: %d' % (R, cnt.mean(), cnt.max(), K, (cnt < K).sum()))


def build():
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + RE, '-o', TOP + '/rtnn_host', RE + '/rtnn_host.cu', '-lcuda'], check=True, env=ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + RE, '-o', TOP + '/rtnn_dev.ptx', RE + '/rtnn_dev.cu'], check=True, env=ENV, capture_output=True)
    T = load('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for stage in (0, 1):
        out = '%s/f3_s%d' % (TOP, stage)
        p = subprocess.run([VENV, RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/rtnn_host', '--out', out, '--rounds', '1' if stage == 0 else '1000'] + FLAGS, capture_output=True, text=True, env=ENV)
        if p.returncode: sys.exit(p.stdout + p.stderr)
        c = subprocess.run([VENV, S3 + '/check_seq.py', out], capture_output=True, text=True, env=ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('f3 cap %d stage %d check_seq ALL PASS' % (CAP, stage), open(out + '.checked').read().strip()[:16], flush=True)


def opts(q, warps, blocks, extra=()):
    i = info(); return ['--load-pts', TOP + '/pts.csv', '--load-q', q, '--r', repr(i['R']), '--warps', str(warps), '--blocks', str(blocks)] + HOST + list(extra)


def gate():
    s0 = TOP + '/f3_s0'; cases = []
    for q, w, b in ((TOP + '/q_w.csv', 1, 1), (TOP + '/q_far.csv', 1, 1), (TOP + '/q.csv', WARPS, BLOCKS)):
        cases.append((s0, [RAW, 's0_f3_%s' % os.path.basename(q), '--mode', 'inject', '--stats-only'] + opts(q, w, b)))
    k = stagegate.suite(TOP + '/f3_s1', cases, RE + '/rtnn_run.py', env=ENV); print('stage 0 passed: %d cases' % k, flush=True)


def ours(label, q, warps, blocks, extra=()):
    return O1.invoke(TOP + '/f3_s1', label, ['--mode', 'real', '--stats-only'] + opts(q, warps, blocks, extra))


def first():
    for tag, q in (('hit', TOP + '/q_w.csv'), ('far', TOP + '/q_far.csv')):
        f = '%s/topk_first_%s_%s.bin' % (RAW, tag, O1.stamp())
        j = ours('first_' + tag, q, 1, 1, ['--topk', str(K), '--topk-out', f, '--repeat', '2'])
        a = np.fromfile(f, np.int32)[:32 * K].reshape(32, K); print('one warp %s: bad vs OptiX %d, mean neighbours %.1f, lists with entries %d of 32' % (tag, j['bad_ours_vs_optix'], j['mean_neighbours'], int((a >= 0).any(1).sum())), flush=True)
        if j['bad_ours_vs_optix']: sys.exit('STOP')
        if tag == 'far' and (a >= 0).any(): sys.exit('STOP: far queries returned neighbours')


def cpu_truth():
    P = np.loadtxt(TOP + '/pts.csv', delimiter=',')[:, :2].astype(np.float32).astype(np.float64); Q = np.loadtxt(TOP + '/q.csv', delimiter=',')[:, :2].astype(np.float32).astype(np.float64); R = info()['R']   # the float32 coordinates both programs see
    tree = cKDTree(P); d, i = tree.query(Q, k=K, distance_upper_bound=R * (1 + 1e-4), workers=-1)
    d2 = np.where(np.isfinite(d), d.astype(np.float64) ** 2, np.inf); return P, Q, R, i, d2


def sorted_lists(ids, d2):
    o = np.argsort(np.where(ids >= 0, d2, np.inf), axis=1, kind='stable'); return np.take_along_axis(ids, o, 1), np.take_along_axis(d2, o, 1)


def exact():
    P, Q, R, ti, td2 = cpu_truth(); R2 = np.float64(np.float32(R) * np.float32(R))
    f = '%s/topk_full_%s.bin' % (RAW, O1.stamp())
    j = ours('exact_full', TOP + '/q.csv', WARPS, BLOCKS, ['--topk', str(K), '--topk-out', f, '--repeat', '3'])
    raw = np.fromfile(f, np.int32); oi = raw[:NQ * K].reshape(NQ, K); od = raw[NQ * K:].view(np.float32).reshape(NQ, K).astype(np.float64)
    out = TOP + '/ark_out.bin'
    if os.path.exists(out): os.remove(out)
    env = dict(os.environ, DEVOUT='1', CB_OFF='1', ARK_OUT=out, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1')
    p = subprocess.run(['timeout', '-k', '2', '300', ARK + '/sample01-knn', TOP + '/ark_u.txt', '100000', str(NQ), repr(R)], cwd=ARK, env=env, capture_output=True, text=True)
    if p.returncode or not os.path.exists(out): sys.exit('STOP Arkade\n' + (p.stdout + p.stderr)[-1500:])
    a = np.fromfile(out, np.dtype([('ind', '<i4'), ('dist', '<f4')])).reshape(NQ, K); ai, ad = a['ind'].astype(np.int64), a['dist'].astype(np.float64)
    res = dict(radius=R, queries=NQ, mean_neighbours=j['mean_neighbours'], bad_ours_vs_optix=j['bad_ours_vs_optix'], capped_queries=int(j.get('capped', 0)))
    def cmp(name, i1, d1, i2, d2):
        s1, e1 = sorted_lists(i1.astype(np.int64), np.where(i1 >= 0, d1, np.inf)); s2, e2 = sorted_lists(i2.astype(np.int64), np.where(i2 >= 0, d2, np.inf))
        fin = np.isfinite(e1) | np.isfinite(e2); same_n = ((s1 >= 0).sum(1) == (s2 >= 0).sum(1))
        close = np.where(fin, np.abs(np.where(np.isfinite(e1), e1, 0) - np.where(np.isfinite(e2), e2, 0)) <= 1e-5 * np.maximum(np.where(np.isfinite(e1), e1, 0), np.where(np.isfinite(e2), e2, 0)) + 1e-12, True).all(1)
        idsame = np.array([set(x[x >= 0].tolist()) == set(y[y >= 0].tolist()) for x, y in zip(s1, s2)])
        res[name] = dict(queries_different_count=int((~same_n).sum()), queries_different_distances=int((~close).sum()), queries_different_id_sets=int((~idsame).sum()), queries_wrong=int((~(same_n & close)).sum()))
    ti_ = np.where(np.isfinite(td2), ti, -1)
    cmp('ours_vs_cpu', oi, od, ti_, td2); cmp('arkade_vs_cpu', ai, ad, ti_, td2); cmp('ours_vs_arkade', oi, od, ai, ad)
    print(json.dumps(res, indent=1)); json.dump(res, open('%s/exact_%s.json' % (RAW, O1.stamp()), 'x'))
    if res['ours_vs_cpu']['queries_wrong']: sys.exit('STOP: ours differs from the CPU')


def timing():
    rows = []
    for rep in range(3):
        j = ours('time_ours_r%d' % rep, TOP + '/q.csv', WARPS, BLOCKS, ['--topk', str(K), '--repeat', '9'])
        ms = j['ttu_ms'][1:]; tk = j['topk_ms'][1:]; rows.append(dict(ours_ms=st.median(ms), topk_ms=st.median(tk), ttu_only_ms=st.median(ms) - st.median(tk)))
        env = dict(os.environ, DEVOUT='1', CB_OFF='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1')
        p = subprocess.run(['timeout', '-k', '2', '300', ARK + '/sample01-knn', TOP + '/ark_u.txt', '100000', str(NQ), repr(info()['R'])], cwd=ARK, env=env, capture_output=True, text=True)
        m = re.search(r'KERNEL queries \d+ ms ([0-9.]+)', p.stdout); rows[-1]['arkade_ms'] = float(m.group(1)) if m else None
        print(rep, rows[-1], flush=True)
    json.dump(rows, open('%s/time_%s.json' % (RAW, O1.stamp()), 'x'))
    print('median ours %.4f ms (top kernel %.4f, ttu_one %.4f), Arkade %.4f ms, ratio %.2f' % (st.median(r['ours_ms'] for r in rows), st.median(r['topk_ms'] for r in rows), st.median(r['ttu_only_ms'] for r in rows), st.median(r['arkade_ms'] for r in rows), st.median(r['ours_ms'] for r in rows) / st.median(r['arkade_ms'] for r in rows)))


def time2():
    """Task 2 (predictions_arkade_timing.md): the same timer for both programs: CUDA events around the whole search (ours: ttu_one + top 50 kernel with no host sync between; Arkade: its owlLaunch2D),
    warm (first launch discarded), median of 10 per process, 3 processes each, interleaved. Run after build, gate, first and exact on the new build."""
    rows = []
    for rep in range(3):
        j = ours('time2_ours_r%d' % rep, TOP + '/q.csv', WARPS, BLOCKS, ['--topk', str(K), '--repeat', '11'])
        o, tk = j['ttu_ms'][1:], j['topk_ms'][1:]
        env = dict(os.environ, DEVOUT='1', CB_OFF='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1', ARK_REPS='10')
        if subprocess.run(['nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(): sys.exit('STOP: GPU 1 has a compute process')
        p = subprocess.run(['timeout', '-k', '2', '300', ARK + '/sample01-knn', TOP + '/ark_u.txt', '100000', str(NQ), repr(info()['R'])], cwd=ARK, env=env, capture_output=True, text=True)
        m = re.search(r'KERNEL_REPS((?: [0-9.]+)+)', p.stdout)
        if not m: sys.exit('STOP: no KERNEL_REPS line\n' + p.stdout[-1500:] + p.stderr[-800:])
        a = [float(x) for x in m.group(1).split()]
        rows.append(dict(ours=o, ours_topk=tk, arkade=a)); print(rep, 'ours median %.4f (min %.4f max %.4f) top50 %.4f | Arkade median %.4f (min %.4f max %.4f)' % (st.median(o), min(o), max(o), st.median(tk), st.median(a), min(a), max(a)), flush=True)
    json.dump(rows, open('%s/time2_%s.json' % (RAW, O1.stamp()), 'x'))
    mo, ma = st.median(st.median(r['ours']) for r in rows), st.median(st.median(r['arkade']) for r in rows)
    print('median of process medians: ours %.4f ms, Arkade %.4f ms, ratio %.3f (uniform 100,000 points, 10,112 queries, K 50, RTX 6000 Ada GPU 1)' % (mo, ma, mo / ma))


if __name__ == '__main__':
    dict(data=data, build=build, gate=gate, first=first, exact=exact, time=timing, time2=time2)[sys.argv[1]]()
