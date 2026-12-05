"""Cost per box entered on RTNN style trees with point queries (predictions: model/boxcost/predictions.md). GPU 1, RTX 4090.
Part A: leaf slot boxes moved out of reach (setup3 --leaf-far), one session per query visits exactly the original tree's nodes. One SM, one block, checked builds, stage gate.

    run.py data PORTO_CSV     points (float32), the 8,192 queries (random sample and Morton order), under /dev/shm/boxcost
    run.py build              host (own walker too), device PTX, stage 0 / 1, check_seq
    run.py trees RAW          --no-ttu: dump each tree with and without --leaf-far; CPU walk: counts against model/v3/counts_24.json
    run.py gate RAW           stage 0 of every case; writes the stage pass marker
    run.py go RAW [SMALL]     stage 1: one warp first (SMALL = only that), then 32 and 16 warps
    run.py fit RAW            CPU"""
import glob, json, os, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import run as T2          # noqa: E402
import stagegate          # noqa: E402
TOP = '/dev/shm/boxcost'
S3 = T2.S3
WRAP = os.path.join(S3, 'run.py')
REGS = ['--remap', '--compact-out', '--sync', '--regs', '64', '--clock']
NQ = 8192
PREP = json.load(open(ROOT + '/model/diag/fair_prep.json'))
SCENES = [(ds, K) for ds in ('uni1m', 'porto1m') for K in (5, 50, 128)]
V3 = {(c['ds'], c['K']): c for c in json.load(open(ROOT + '/model/v3/counts_24.json'))}


def radius(ds, K):
    return float(np.float32(PREP[ds]['r99'][str(K)]))


def scene(ds, K):
    return 'pts:%s/%s.f32:%r' % (TOP, ds, radius(ds, K))


def morton(P):
    lo, hi = P.min(0), P.max(0); q = ((P - lo) / np.where(hi > lo, hi - lo, 1) * 1023).astype(np.uint64)
    c = np.zeros(len(P), np.uint64)
    for b in range(10):
        for a in range(3):
            c |= ((q[:, a] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + a)
    return np.argsort(c, kind='stable')


def data(porto_csv):
    os.makedirs(TOP, exist_ok=True)
    pts = dict(uni1m=np.random.default_rng(11).random((1000000, 3)).astype(np.float32),
               porto1m=np.loadtxt(porto_csv, delimiter=',', dtype=np.float64).astype(np.float32))
    for ds, P in pts.items():
        assert P.shape == (1000000, 3)
        P.tofile('%s/%s.f32' % (TOP, ds))
        S = P[np.random.default_rng(15).choice(len(P), 20000, replace=False)]   # v3's sample (counts.py)
        S.tofile('%s/%s_s20000.f32' % (TOP, ds))
        for order, Q in (('rand', S[:NQ]), ('mort', S[:NQ][morton(S[:NQ])])):
            a = np.zeros((NQ, 8), '<f4'); a[:, :3] = Q; a[:, 6] = 1.0; a[:, 7] = 1e-16
            a.tofile('%s/%s_%s.rays' % (TOP, ds, order)); Q.tofile('%s/%s_%s.q' % (TOP, ds, order))
            a[:32].tofile('%s/%s_%s_one.rays' % (TOP, ds, order))
        print(ds, 'written')


def build():
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    T2.sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', os.path.join(S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
    T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', os.path.join(S3, 'setup3_aabb_dev.cu')])
    T2.sh(['g++', '-O2', '-fopenmp', '-o', TOP + '/walk', ROOT + '/model/v3/walk.cpp'])
    open(TOP + '/words.txt', 'w').write(' '.join(T2.words_of('none')) + '\n')
    for stage in (0, 1):
        b = '%s/setup3_s%d' % (TOP, stage)
        T2.sh([T2.VENV, os.path.join(S3, 'build_patch.py'), '--stage', str(stage), '--bin', TOP + '/setup3', '--out', b] + REGS)
        out = T2.sh([T2.VENV, os.path.join(S3, 'check_seq.py'), b])
        assert 'ALL PASS' in out.strip().splitlines()[-1], out
        print('stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])


def stamp(raw, name):
    return os.path.join(raw, '%s_%s.json' % (name, time.strftime('%Y%m%dT%H%M%S')))


def args(ds, K, order, warps, out, one=False, extra=()):
    return ['file:%s/%s_%s%s.rays' % (TOP, ds, order, '_one' if one else ''), 'zero', out, '--scene', scene(ds, K), '--aabb', '--warps', str(warps)] + list(extra)


def launch(binp, a):
    p = subprocess.run([T2.VENV, WRAP, binp] + a, capture_output=True, text=True, env=T2.ENV, timeout=120)
    log = p.stdout + p.stderr
    open(a[2][:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log:
        sys.exit('STOP: run failed (%s)\n%s' % (a[2], log[-3000:]))
    return log


def walk(gas, qfile):
    o = subprocess.run([TOP + '/walk', gas, qfile], capture_output=True, text=True, check=True).stdout.split('\n')
    return tuple(int(x) for x in o[0].split()), np.array([l.split() for l in o[1:] if l], np.int64)


def trees(raw):
    res = {}
    for ds, K in SCENES:
        r = {}
        for lf in (False, True):
            out = stamp(raw, 'tree_%s_%d_%d' % (ds, K, lf)); g = '%s/%s_%d%s.gas' % (TOP, ds, K, '_lf' if lf else '')
            launch(TOP + '/setup3_s0', args(ds, K, 'rand', 1, out, True, ['--no-ttu', '--dump-gas', g] + (['--leaf-far'] if lf else [])))
        hdr, C = walk('%s/%s_%d.gas' % (TOP, ds, K), '%s/%s_s20000.f32' % (TOP, ds))
        v = V3[(ds, K)]; mine = C.mean(0)
        r.update(nodes_in_tree=hdr[0], v3_nodes_in_tree=v['nodes_in_tree'], n=float(mine[0]), l=float(mine[1]), q=float(mine[2]), v3=[v['n_mean'], v['l_mean'], v['q_mean']])
        r['match'] = bool(np.all(np.abs(mine / np.array(r['v3']) - 1) < 0.01))
        for order in ('rand', 'mort'):
            _, A = walk('%s/%s_%d.gas' % (TOP, ds, K), '%s/%s_%s.q' % (TOP, ds, order))
            _, B = walk('%s/%s_%d_lf.gas' % (TOP, ds, K), '%s/%s_%s.q' % (TOP, ds, order))
            assert np.array_equal(A[:, 0], B[:, 0]), 'node visits differ after the edit'
            r[order] = dict(n=A[:, 0].tolist(), l=A[:, 1].tolist(), l_after=int(B[:, 1].sum()))
        res['%s_%d' % (ds, K)] = r
        print(ds, K, 'nodes in tree %d (v3 %d); n l q %.2f %.2f %.2f (v3 %s) match %s; leaf entries after edit %d' % (hdr[0], v['nodes_in_tree'], *mine, r['v3'], r['match'], r['rand']['l_after']), flush=True)
        for lf in ('', '_lf'):
            os.remove('%s/%s_%d%s.gas' % (TOP, ds, K, lf))
    json.dump(res, open(stamp(raw, 'trees'), 'x'))


def gate(raw):
    cases = []
    for ds, K in SCENES:
        a = args(ds, K, 'rand', 32, stamp(raw, 's0_%s_%d' % (ds, K)), extra=['--leaf-far', '--repeat', '1'])
        cases.append((TOP + '/setup3_s0', a))
    os.environ['TTU_GPU'] = '1'
    n = stagegate.suite(TOP + '/setup3_s1', cases, WRAP, env=T2.ENV)
    print('stage 0 passed,', n, 'cases')


def go(raw, small):
    plan = [(1, True)] + ([] if small else [(32, False), (16, False)])
    for warps, one in plan:
        for ds, K in SCENES:
            for order in ('rand', 'mort'):
                if one and (order == 'mort'):
                    continue
                out = stamp(raw, 's1_%s_%d_%s_w%d' % (ds, K, order, warps))
                log = launch(TOP + '/setup3_s1', args(ds, K, order, warps, out, one, ['--leaf-far', '--repeat', '5']))
                if 'ttu_one: no error' not in log:
                    sys.exit('STOP: ' + out)
                lf = [json.load(open(f))['lf'] for f in [out] + sorted(glob.glob(out + '.p0c*'))]
                tot = {k: sum(x[k] for x in lf) for k in lf[0]}
                print('%-8s K %-3d %s warps %2d ok: %s' % (ds, K, order, warps, tot), flush=True)
                if tot['pending'] > tot['lanes'] // 100:
                    sys.exit('STOP: traversals did not finish in one session')


def fit(raw):
    T = json.load(open(sorted(glob.glob(raw + '/trees_*.json'))[-1]))
    res = []
    for ds, K in SCENES:
        for order in ('rand', 'mort'):
            for warps in (16, 32):
                f = sorted(glob.glob('%s/s1_%s_%d_%s_w%d_*.json' % (raw, ds, K, order, warps)))[-1]
                files = [f] + sorted(glob.glob(f + '.p0c*'), key=lambda x: int(x.rsplit('c', 1)[1]))
                n = np.array(T['%s_%d' % (ds, K)][order]['n']); per = 32 * warps
                assert len(files) == NQ // per
                cyc = []; nodes = []; tail = []
                for c, x in enumerate(files):
                    L = json.load(open(x))['launches'][1:]
                    wc = [l['per_block'][0]['warp_clk'] for l in L]
                    cyc.append(st.median([max(e for _, e in w) - min(s for s, _ in w) for w in wc]))
                    nodes.append(int(n[c * per:(c + 1) * per].sum()))
                    tail.append(st.median([st.median([e - s for s, e in w]) / (max(e for _, e in w) - min(s for s, _ in w)) for w in wc]))
                r = dict(ds=ds, K=K, order=order, warps=warps, n_mean=float(n.mean()), cyc_per_node=sum(cyc) / sum(nodes), cyc_per_query=sum(cyc) / NQ,
                         chunk_min=min(c / m for c, m in zip(cyc, nodes)), chunk_max=max(c / m for c, m in zip(cyc, nodes)), median_warp_share=st.median(tail))
                res.append(r)
                print('%-8s K %-3d %s w%-2d nodes/query %7.1f  cycles/node %.3f (chunks %.3f to %.3f)  median warp lasts %.2f of the chunk' % (ds, K, order, warps, r['n_mean'], r['cyc_per_node'], r['chunk_min'], r['chunk_max'], r['median_warp_share']))
    json.dump(res, open(stamp(raw, 'fit'), 'x'), indent=1)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'data':
        data(sys.argv[2])
    elif c == 'build':
        build()
    else:
        os.makedirs(sys.argv[2], exist_ok=True)
        if c == 'go':
            go(sys.argv[2], len(sys.argv) > 3)
        else:
            dict(trees=trees, gate=gate, fit=fit)[c](sys.argv[2])
