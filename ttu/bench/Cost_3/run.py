"""Per node and per triangle costs with RANDOM rays (predictions: model/predictions_cost3.md). Three parts, all with rays that hit nothing. GPU 1.
  chain: the hand built chains of Cost_1 (M = 4, 8, 16 nodes, 1 and 12 used slots), every lane its own ray (all rays enter every node and miss every leaf box).
  tri:   one node triangle scenes par:N:s (12 leaf slots), every lane its own +z ray inside every leaf box, parallel to every triangle.
  soup:  100,000 tiny triangles, independent random rays; one ray per launch (32 copies), node and leaf slot counts per ray from the dumped tree (CPU).

    run.py build                      checked builds under /dev/shm/cost3 (no GPU run)
    run.py geom RAW
    run.py go RAW STAGE STATE WARPS NAME...   STATE cold | warm | flush; NAME c<N>_<M> or par:N:s
    run.py soup RAW STAGE STATE       STATE cold | warm | flush; run.py soupthr RAW STAGE (32 warps, 1,024 different rays)
    run.py fit RAW                    CPU"""
import glob, json, os, re, statistics as st, struct, subprocess, sys
import importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEM = os.path.join(HERE, '..', 'Trav_sem')
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5'))
import gas  # noqa: E402
sys.path.insert(0, SEM)
import trees  # noqa: E402
sys.path.insert(0, SEM)
import run as T2  # noqa: E402
spec = importlib.util.spec_from_file_location('cost1', os.path.join(HERE, '..', 'Cost_1', 'run.py')); K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)

TOP = '/dev/shm/cost3'
SOUP = 'soup:100000:0.05'
NSOUP = 96
BUILDS = {'cold': K.REGS, 'warm': ['--remap', '--compact-out', '--twice', '--clock']}
TRIS = [12, 20, 28, 36, 44, 52, 59]


def rays_chain(n):
    g = np.random.default_rng(11)
    o = np.column_stack([np.full(n, -10.0), g.uniform(-1.4, 1.4, (n, 2))])
    d = np.column_stack([np.ones(n), g.uniform(-0.015, 0.015, (n, 2))]); d /= np.linalg.norm(d, axis=1)[:, None]
    return o, d


def rays_tri(n):
    g = np.random.default_rng(12)
    o = np.column_stack([g.uniform(-0.4, 0.4, n), g.uniform(-0.2, 0.2, n), np.full(n, -2.0)])
    return o, np.tile([0.0, 0.0, 1.0], (n, 1))


def rays_soup(n):
    g = np.random.default_rng(13)
    o = g.uniform(-1, 1, (n, 3))
    d = g.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    return o, d


def write(path, o, d):
    a = np.column_stack([o, np.zeros(len(o)), d, np.full(len(o), 1e16)]).astype('<f4')
    open(path, 'wb').write(a.tobytes())


def build():
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    for kind, dev in (('cust', 'setup3_aabb_dev.cu'), ('tri', 'setup3_dev.cu')):
        d = os.path.join(TOP, kind); os.makedirs(d, exist_ok=True)
        T2.sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', d + '/setup3', os.path.join(T2.S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
        T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', d + '/setup3_dev.ptx', os.path.join(T2.S3, dev)])
        open(d + '/words.txt', 'w').write(' '.join(T2.words_of('none')) + '\n')
        for state, flags in BUILDS.items():
            for stage in (0, 1):
                b = '%s/%s_s%d' % (d, state, stage)
                T2.sh([T2.VENV, os.path.join(T2.S3, 'build_patch.py'), '--stage', str(stage), '--bin', d + '/setup3', '--out', b] + flags)
                out = T2.sh([T2.VENV, os.path.join(T2.S3, 'check_seq.py'), b])
                assert 'ALL PASS' in out.strip().splitlines()[-1], out
                print(kind, state, 'stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    for w in (1, 32):
        write('%s/chain_w%d.bin' % (TOP, w), *rays_chain(32 * w))
        write('%s/tri_w%d.bin' % (TOP, w), *rays_tri(32 * w))
    o, d = rays_soup(NSOUP)
    write(TOP + '/soup_lat.bin', np.repeat(o, 32, 0), np.repeat(d, 32, 0))     # chunk i = ray i on all 32 lanes
    write(TOP + '/soup_thr.bin', *rays_soup(1024))


def go(binp, out, ray, extra):
    return K.go(binp, out, 'file:' + ray, extra)


def run(raw, stage, state, warps, names):
    for name in names:
        o = T2.stamp(raw, 's%d_%s_w%d_%s' % (stage, state, warps, name.replace(':', '')))
        extra = ['--warps', str(warps), '--repeat', '30' if stage else '2'] + (['--flush', '256'] if state == 'flush' else [])
        bs = '%s_s%d' % ('warm' if state == 'warm' else 'cold', stage)
        m = re.fullmatch(r'c(\d+)_(\d+)', name)
        if m:
            t = K.chain(int(m[1]), int(m[2]))
            g = json.load(open(TOP + '/geom.json'))
            f = '%s/%s.patch' % (TOP, name)
            open(f, 'wb').write(trees.patch_file(t, g['root_off'], g['rec_off']))
            j, log = go('%s/cust/%s' % (TOP, bs), o, '%s/chain_w%d.bin' % (TOP, warps), ['--aabb', '--scene', T2.SCENE, '--gas-patch', f, '--dump-gas', o[:-5] + '.gas'] + extra)
            trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), t)
            assert all(x[0] == 0 for x in j['islog']), 'a ray is not missing every leaf'
        else:
            j, log = go('%s/tri/%s' % (TOP, bs), o, '%s/tri_w%d.bin' % (TOP, warps), ['--scene', name] + extra)
            assert not any(r['hit'] for r in j['ref']), 'a ray hits a triangle'
        if 'ttu_one: no error' not in log:
            sys.exit('STOP: ' + o)
        print(name, state, 'stage', stage, 'warps', warps, 'ok', flush=True)


def soup(raw, stage, state):
    o = T2.stamp(raw, 's%d_%s_soup' % (stage, state))
    bs = '%s_s%d' % ('warm' if state == 'warm' else 'cold', stage)
    extra = ['--scene', SOUP, '--gopaque', '--warps', '1', '--repeat', '4' if stage else '1', '--dump-gas', o[:-5] + '.gas'] + (['--flush', '256'] if state == 'flush' else [])
    j, log = go('%s/tri/%s' % (TOP, bs), o, TOP + '/soup_lat.bin', extra)
    if 'ttu_one: no error' not in log:
        sys.exit('STOP: ' + o)
    print('soup', state, 'stage', stage, 'ok; OptiX hits among rays:', sum(r['hit'] for r in j['ref'][::32]), flush=True)


def soupthr(raw, stage):
    o = T2.stamp(raw, 's%d_thr_soup' % stage)
    j, log = go('%s/tri/cold_s%d' % (TOP, stage), o, TOP + '/soup_thr.bin', ['--scene', SOUP, '--gopaque', '--warps', '32', '--repeat', '30' if stage else '2', '--dump-gas', o[:-5] + '.gas'])
    if 'ttu_one: no error' not in log:
        sys.exit('STOP: ' + o)
    print('soup throughput stage', stage, 'ok', flush=True)


def counts(gasfile, o, d):
    """nodes entered and leaf slots hit per ray (box tests in float64; rays that hit no triangle visit exactly these, whatever the order)."""
    data = open(gasfile, 'rb').read()
    W = gas.walk(data)
    kids = {}
    for off in W:
        kids[off] = [(kind, c, np.array(box, float)) for s, kind, c, box in gas.slots(data, off)]
    root = struct.unpack_from('<Q', data, 0x20)[0]
    out = []
    for oo, dd in zip(o.astype('<f4').astype(float), d.astype('<f4').astype(float)):
        n = l = 0
        stack = [root]
        while stack:
            off = stack.pop(); n += 1
            if not kids[off]:
                continue
            B = np.array([k[2] for k in kids[off]])
            t0 = (B[:, :, 0] - oo) / dd; t1 = (B[:, :, 1] - oo) / dd
            hit = np.maximum(np.minimum(t0, t1).max(1), 0) <= np.maximum(t0, t1).min(1)
            for (kind, c, _), h in zip(kids[off], hit):
                if h:
                    if kind == 'leaf':
                        l += 1
                    else:
                        stack.append(c)
        out.append((n, l))
    return np.array(out)


def stats(path):
    j = json.load(open(path))
    L = j['launches'][1:] or j['launches']
    w = j['warps']
    return dict(lat=st.median([e - s for l in L for s, e in l['warp_clk']]), rpc=st.median([(max(e for _, e in l['warp_clk']) - min(s for s, _ in l['warp_clk'])) / (32 * w) for l in L]))


def latest(raw, pat):
    f = sorted(glob.glob('%s/%s_2*.json' % (raw, pat)))
    return f[-1] if f else None


def fit(raw):
    for state, w, key in (('cold', 1, 'lat'), ('warm', 1, 'lat'), ('flush', 1, 'lat'), ('cold', 32, 'rpc')):
        for n in (1, 12):
            y = [stats(latest(raw, 's1_%s_w%d_c%d_%d' % (state, w, n, m)))[key] for m in (4, 8, 16)]
            k, q = np.polyfit([4, 8, 16], y, 1)
            print('chain %-5s %2d warps %2d slots: %s | per node %.2f intercept %.1f' % (state, w, n, ['%.1f' % v for v in y], k, q))
        t = [(N, latest(raw, 's1_%s_w%d_par%ds' % (state, w, N))) for N in TRIS]
        t = [(N, stats(f)[key]) for N, f in t if f]
        if t:
            k, q = np.polyfit(*zip(*t), 1)
            print('one node triangles %-5s warps %2d: %s | per triangle %.2f intercept %.1f' % (state, w, ['%d:%.0f' % a for a in t], k, q))
    o, d = rays_soup(NSOUP)
    f = latest(raw, 's1_cold_soup')
    C = counts(f[:-5] + '.gas', o, d)
    ref = json.load(open(f))['ref'][::32]
    keep = np.array([r['hit'] == 0 for r in ref])
    print('soup: %d of %d rays miss everything; nodes %d..%d (median %d), leaf slots %d..%d (median %d), correlation %.3f' % (keep.sum(), NSOUP, C[keep, 0].min(), C[keep, 0].max(), np.median(C[keep, 0]), C[keep, 1].min(), C[keep, 1].max(), np.median(C[keep, 1]), np.corrcoef(C[keep].T)[0, 1]))
    for state in ('cold', 'warm', 'flush'):
        base = latest(raw, 's1_%s_soup' % state)
        lat = []
        for i in range(NSOUP):
            p = base if i == 0 else base + '.p0c%d' % i
            j = json.load(open(p))
            lat.append(st.median([e - s for l in j['launches'][1:] for s, e in l['warp_clk']]))
        y = np.array(lat)[keep]
        for label, X in (('nodes + leaf slots', C[keep]), ('nodes only', C[keep][:, :1]), ('all boxes entered (nodes + leaves)', C[keep].sum(1)[:, None])):
            A = np.column_stack([np.ones(len(y)), X])
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            res = y - A @ c
            se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (res @ res) / (len(y) - A.shape[1]))
            print('soup %-5s %-34s: %s | rms %.0f, R2 %.3f' % (state, label, ', '.join('%.0f (se %.0f)' % z for z in zip(c, se)), res.std(), 1 - res.var() / y.var()))
        print('   latency median %.0f; per node entered, median %.1f' % (np.median(y), np.median(y / C[keep, 0])))
    f = latest(raw, 's1_thr_soup')
    if f:
        o, d = rays_soup(1024)
        C = counts(f[:-5] + '.gas', o, d)
        r = stats(f)['rpc']
        print('soup throughput, 32 warps: %.2f cycles per ray per SM; mean nodes %.1f, leaf slots %.1f per ray: %.3f cycles per node entered' % (r, C[:, 0].mean(), C[:, 1].mean(), r / C[:, 0].mean()))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'geom':
            o = T2.stamp(raw, 'geom')
            go(TOP + '/cust/cold_s0', o, TOP + '/chain_w1.bin', ['--aabb', '--scene', T2.SCENE, '--warps', '1', '--no-ttu', '--dump-gas', o[:-5] + '.gas'])
            d = open(o[:-5] + '.gas', 'rb').read()
            j = dict(root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0]); json.dump(j, open(TOP + '/geom.json', 'w')); print(j)
        elif cmd == 'go':
            run(raw, int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6:])
        elif cmd == 'soup':
            soup(raw, int(sys.argv[3]), sys.argv[4])
        elif cmd == 'soupthr':
            soupthr(raw, int(sys.argv[3]))
        elif cmd == 'fit':
            fit(raw)
