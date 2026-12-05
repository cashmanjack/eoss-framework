"""Clean RTNN reruns (predictions: model/predictions_clean.md). GPU 1, OptiX and plain CUDA only, no TTU code. Raw (private) on local scratch.

    /usr/bin/python3 -I run.py cells      the 24 CLOVER cells: table binary, clean binary, probe binary (K 50), hubs; exactness of every query of the clean binary
    /usr/bin/python3 -I run.py fit12      the 12 F127 launch configurations: clean, q11 recorder build with the recorder off, lane probe build with the probe off
    /usr/bin/python3 -I run.py report     tables, winners, frozen model scores (nothing refitted)
"""
import glob, importlib.util, json, os, re, shutil, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sp = importlib.util.spec_from_file_location('fr', os.path.join(ROOT, 'notes', 'q40', 'fair_run.py')); fr = importlib.util.module_from_spec(sp); sp.loader.exec_module(fr)
RAW = '/local/scratch/a/cashman3/raw/clean'; S = '/dev/shm/clean'
CLEAN = sorted(glob.glob(os.path.expanduser('~/thirdparty/blind/rtnn_clean_*')))[-1]
PROBE = os.path.expanduser('~/thirdparty/div1/rtnn/src/build/bin/optixNSearch')
Q11 = sorted(glob.glob(fr.P + '/rebuild/rtnn_rt_q11b_*/bin/optixNSearch'))[-1]
KS = (5, 50, 128)
stamp = lambda: time.strftime('%Y%m%dT%H%M%S')
clean = lambda K: '%s/k%d/bin/optixNSearch' % (CLEAN, K)
med = st.median


def one(exe, args, out, tmo=900, env=None):
    rc, _ = fr.run([exe] + args, out, tmo, env=env or fr.ENV, cwd=os.path.dirname(exe))
    t = open(out).read()
    if rc: sys.exit('STOP rc %d %s\n%s' % (rc, out, t[-2000:]))
    return t


def times(t):
    g = lambda k: float(re.search(k + r': ([\d.e+-]+) ms', t)[1])
    r = dict(rc=0, sort=g('time sort and/or partition queries'), geom=g('time create and upload geometry'), search=g('time search compute'))
    r['total_dev'] = r['sort'] + r['geom'] + r['search']
    k = re.search(r'KERNEL queries \d+ ms ([\d.]+)', t)
    if k: r['kernel'] = float(k[1])
    return r


def exactness(pre, tree, src_sorted, n_src, K, r):
    """Every query of every batch against a kd tree of the source (coincident points excluded, as RTNN's knn mode)."""
    T = dict(queries=0, full=0, full_exact=0, short=0, short_exact=0, exact_all=0, batches=0)
    seen_q = []
    for rfile in sorted(glob.glob(pre + '_r_b*.bin')):
        b = rfile.split('_r_b')[1][:-4]
        q = np.fromfile(pre + '_q_b%s.bin' % b, np.float32).reshape(-1, 3); pb = np.fromfile(pre + '_p_b%s.bin' % b, np.float32).reshape(-1, 3)
        res = np.memmap(rfile, np.uint32, 'r').reshape(len(q), K)
        if len(pb) != n_src or not np.array_equal(pb[np.lexsort(pb.T)], src_sorted): sys.exit('STOP load check: points')
        seen_q.append(q); pbd = pb.astype(np.float64)
        for s in range(0, len(q), 100000):
            qq = q[s:s + 100000].astype(np.float64); R = res[s:s + 100000].astype(np.int64); R[R == 0xFFFFFFFF] = -1
            dt = tree.query(qq, k=K + 1, workers=-1)[0]
            truth = dt[:, 1:K + 1].copy()                      # right where the only point at distance 0 is the query itself
            odd = np.flatnonzero((dt[:, 0] != 0) | (dt[:, 1] == 0))
            if len(odd):
                z = tree.query_ball_point(qq[odd], 0.0, return_length=True, workers=-1)
                top = 1
                while len(odd) and top <= 2 * z.max():
                    m = (z <= top) & (z > (top // 2 if top > 1 else -1))
                    if m.any():
                        d = tree.query(qq[odd[m]], k=K + top, workers=-1)[0]
                        for j, i in enumerate(odd[m]): truth[i] = d[j][z[m][j]:z[m][j] + K]
                    top *= 2
            valid = (R >= 0) & (R < len(pb)); idx = np.where(valid, R, 0)
            dr = np.linalg.norm(pbd[idx] - qq[:, None, :], axis=2); dr[~valid] = np.inf; dr.sort(axis=1)
            srt = np.sort(R, axis=1); dup = ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any(1)
            near = np.abs(dr - truth) <= 1e-6 * np.maximum(truth, 1e-12)
            full = truth[:, K - 1] <= r * (1 - 1e-6)           # the whole answer lies inside the radius
            ok_all = valid.all(1) & ~dup & near.all(1)
            ok_short = ~dup & (near | (truth > r * (1 - 1e-6))).all(1)   # short: at least every true neighbor inside r
            T['queries'] += len(qq); T['full'] += int(full.sum()); T['full_exact'] += int((ok_all & full).sum())
            T['short'] += int((~full).sum()); T['short_exact'] += int((ok_short & ~full).sum()); T['exact_all'] += int(ok_all.sum())
        T['batches'] += 1
    a = np.concatenate(seen_q)
    if len(a) != n_src or not np.array_equal(a[np.lexsort(a.T)], src_sorted): sys.exit('STOP load check: queries')
    return T


def cells():
    from scipy.spatial import cKDTree
    os.makedirs(RAW + '/out', exist_ok=True); os.makedirs(S, exist_ok=True)
    prep = json.load(open(sorted(glob.glob(os.path.join(ROOT, 'notes', 'q40', 'fair_prep_*.json')))[-1])); TS = stamp()
    fo = open('%s/cells_%s.jsonl' % (RAW, TS), 'x')
    for ds, info in prep.items():
        orig = fr.D + info['file']
        f = fr.D + (ds.replace('arkR_', 'arkRc_') + '.csv') if ds.startswith('arkR') else orig
        pts = np.array(open(orig).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32)
        tree = cKDTree(pts.astype(np.float64)); ss = pts[np.lexsort(pts.T)]
        for K in KS:
            r = info['r99'][str(K)]; args = ['-f', f, '-sm', 'knn', '-r', repr(r), '-k', str(K), '-p', '0', '-s', '0', '-m', '0', '-d', '0']
            builds = [('table', fr.rtb(K, False)), ('clean', clean(K))] + ([('probe', PROBE)] if K == 50 else [])
            c = dict(ds=ds, K=K, radius=r, n=len(pts), runs={n: [] for n, _ in builds})
            for i in range(3):
                for name, exe in builds:
                    c['runs'][name].append(times(one(exe, args, '%s/out/%s_k%d_%s_%d_%s.txt' % (RAW, ds, K, name, i, TS))))
            h = one(fr.CLV, ['2', orig, str(info['N']), str(info['N']), str(K), '3', '0', '7'], '%s/out/%s_k%d_hubs_%s.txt' % (RAW, ds, K, TS))
            c['hubs_ms'] = [int(m[1]) / 1e6 for m in re.finditer(r'^(\d+), rep', h, re.M)]
            pre = '%s/chk_%s_k%d' % (S, ds, K)
            one(clean(K), args + ['-c', '1'], '%s/out/%s_k%d_check_%s.txt' % (RAW, ds, K, TS), 1800, env=dict(fr.ENV, RTNN_NBOUT=pre))
            c['exact'] = exactness(pre, tree, ss, len(pts), K, r)
            for x in glob.glob(pre + '_*'): os.remove(x)
            fo.write(json.dumps(c) + '\n'); fo.flush()
            e = c['exact']
            print('%-16s K %-3d dev ms %s | search %s | hubs %.1f | all queries exact %.3f%% | full %d/%d short %d/%d' % (ds, K, ' '.join('%s %.2f' % (n, med(x['total_dev'] for x in v)) for n, v in c['runs'].items()),
                  ' '.join('%.3f' % med(x['search'] for x in v) for v in c['runs'].values()), med(c['hubs_ms']), 100 * e['exact_all'] / e['queries'], e['full_exact'], e['full'], e['short_exact'], e['short']), flush=True)


def fit12():
    sys.path.insert(0, os.path.join(ROOT, 'model', 'blind_tools')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Base_1'))
    os.environ['BASE_GPU'] = '1'
    import blind_common as bc, base_common as B
    env = B.env(extra={'RTNN_DRAM_GB': '11.5958'})
    sp2 = importlib.util.spec_from_file_location('pr', os.path.join(ROOT, 'model', 'predict_rtnn.py')); pr = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(pr)
    os.makedirs(S + '/data', exist_ok=True); os.makedirs(RAW, exist_ok=True)
    if not os.path.exists(S + '/data/u1e6.txt'): pr.gen(S + '/data')
    B.WARM_BIN = S + '/warm'
    if not os.path.exists(B.WARM_BIN): subprocess.run([fr.CH + '/bin/nvcc', '-O2', '-arch=sm_89', '-o', B.WARM_BIN, os.path.join(ROOT, 'ttu', 'bench', 'Base_1', 'warm.cu')], check=True, env=fr.ENV)
    builds = [('clean', clean(50)), ('q11', Q11), ('probe', PROBE)]
    out = []
    for name, _, rs in pr.CFG:
        for r in rs:
            for order, flags in (('sorted', []), ('unsorted', ['-qs', '0', '-ps', '0'])):
                runs = {n: [] for n, _ in builds}
                for i in range(5):
                    for n, exe in builds:
                        fr.idle()
                        x = bc.run_full(B, [exe, '-f', '%s/data/%s.txt' % (S, name), '-r', str(r), '-k', '50', '-p', '0', '-s', '0', '-m', '0', '-d', '0'] + flags, os.path.dirname(exe), env, 300)
                        t = x.pop('stdout') + x['stderr']
                        if x['rc']: sys.exit('STOP %s' % t[-2000:])
                        kr = re.search(r'KERNEL queries \d+ ms ([\d.]+)', t); sm = re.search(r'time search compute: ([\d.e+-]+) ms', t)   # unsorted runs print no sort timer
                        runs[n].append(dict(kernel=float(kr[1]), search=float(sm[1]), full_clock=x['clock']['full_clock']))
                c = dict(set=name, r=r, order=order, runs=runs); out.append(c)
                k = {n: med([y['kernel'] for y in v if y['full_clock']] or [y['kernel'] for y in v]) for n, v in runs.items()}
                print('%s r %.0f %-8s kernel ms clean %.4f q11 %.4f probe %.4f | q11/clean %.3f probe/clean %.3f' % (name, r, order, k['clean'], k['q11'], k['probe'], k['q11'] / k['clean'], k['probe'] / k['clean']), flush=True)
    json.dump(out, open('%s/fit12_%s.json' % (RAW, stamp()), 'x'))


if __name__ == '__main__':
    {'cells': cells, 'fit12': fit12}[sys.argv[1]]()
