"""Per test cost study (predictions: model/predictions_cost1.md). One group copied from OptiX (checked --remap --compact-out --sync --regs 64 --clock build),
one ray repeated on every lane, no ray hits anything: one session per ray. GPU 1.

    run.py build                       hosts, PTX, stage 0 / 1 for custom (hand built chains) and triangle scenes, under /dev/shm/cost (no GPU run)
    run.py dumps RAW                   --no-ttu: dummy custom GAS geometry, and the triangle structure of every candidate par:N:s scene
    run.py shapes RAW                  CPU: nodes, leaf slots, triangles per leaf of every dumped scene
    run.py go RAW STAGE WARPS NAME...  NAME = c<N>_<M> (chain of M nodes with N used slots) or par:N:s
    run.py fit RAW                     CPU: medians and fits"""
import glob, json, os, re, shutil, statistics as st, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEM = os.path.join(HERE, '..', 'Trav_sem')
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5'))
import gas  # noqa: E402
sys.path.insert(0, SEM)
import trees  # noqa: E402
sys.path.insert(0, SEM)
import run as T2  # noqa: E402
from trees import Leaf, Node  # noqa: E402

TOP = '/dev/shm/cost'
REGS = ['--remap', '--compact-out', '--sync', '--regs', '64', '--clock']
CHAINS = [(n, m) for m in (4, 8, 16) for n in range(1, 13)]
PARS = list(range(1, 65)) + [80, 96, 128, 192, 256]
RAY = ((-10.0, 0.0, 0.0), 0.0, (1.0, 0.0, 0.0), 1e16)


def chain(n, m):
    """m nodes in a line; each has n used slots: slot 0 leads on (the ray enters it), the other n - 1 are leaf boxes the ray misses. The last node: n missed leaves."""
    lab = [0]

    def miss(k):
        l = lab[0]; lab[0] += 1
        return Leaf(((20 + 18 * k, 26 + 18 * k), (220, 230), (96, 160)), l)

    def rec(level):
        if level == m - 1:
            return Node(*[miss(k) for k in range(n)], box=((8, 240), (96, 230), (96, 160)))
        return Node(rec(level + 1), *[miss(k) for k in range(n - 1)], box=((8, 240), (96, 230), (96, 160)))
    return rec(0)


def build():
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'bittu', 'compute'))
    import validate_gpu
    for kind, dev in (('cust', 'setup3_aabb_dev.cu'), ('tri', 'setup3_dev.cu')):
        d = os.path.join(TOP, kind); os.makedirs(d, exist_ok=True)
        T2.sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', d + '/setup3', os.path.join(T2.S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
        T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', d + '/setup3_dev.ptx', os.path.join(T2.S3, dev)])
        open(d + '/words.txt', 'w').write(' '.join(T2.words_of('none')) + '\n')
        for stage in (0, 1):
            b = '%s/setup3_s%d' % (d, stage)
            T2.sh([T2.VENV, os.path.join(T2.S3, 'build_patch.py'), '--stage', str(stage), '--bin', d + '/setup3', '--out', b] + REGS)
            out = T2.sh([T2.VENV, os.path.join(T2.S3, 'check_seq.py'), b])
            assert 'ALL PASS' in out.strip().splitlines()[-1], out
            print(kind, 'stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    open(TOP + '/ray.bin', 'wb').write(struct.pack('<8f', *RAY[0], RAY[1], *RAY[2], RAY[3]) * (32 * 32))


def go(binp, out, ray, extra):
    import subprocess
    p = subprocess.run([T2.VENV, os.path.join(T2.S3, 'run.py'), binp, ray, 'zero', out] + extra, capture_output=True, text=True, env=T2.ENV)
    log = p.stdout + p.stderr
    open(out[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log:
        sys.exit('STOP: run failed (%s)\n%s' % (out, log[-3000:]))
    return json.load(open(out)), log


def dumps(raw):
    g = T2.stamp(raw, 'geom')
    go(TOP + '/cust/setup3_s0', g, 'file:' + TOP + '/ray.bin', ['--aabb', '--scene', T2.SCENE, '--warps', '32', '--no-ttu', '--dump-gas', g[:-5] + '.gas'])
    d = open(g[:-5] + '.gas', 'rb').read()
    j = dict(root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0], size=len(d))
    json.dump(j, open(TOP + '/geom.json', 'w')); print(j)
    for n in PARS:
        o = T2.stamp(raw, 'dump_par%d' % n)
        go(TOP + '/tri/setup3_s0', o, 't2', ['--scene', 'par:%d:s' % n, '--warps', '1', '--no-ttu', '--dump-gas', o[:-5] + '.gas', '--dump-tris', o[:-5] + '.tris'])
    print('dumped', len(PARS), 'scenes')


def shape(raw, n):
    f = sorted(glob.glob('%s/dump_par%d_2*.json' % (raw, n)))[-1][:-5]
    d = open(f + '.gas', 'rb').read()
    tris = np.fromfile(f + '.tris', '<f4').reshape(-1, 3, 3)
    W = gas.walk(d)
    leaves = [box for off in W for s, kind, c, box in gas.slots(d, off) if kind == 'leaf']
    per = [0] * len(leaves)
    refs = 0
    for t in tris:
        lo, hi = t.min(0), t.max(0)
        fit = [(np.prod([b[a][1] - b[a][0] + 1e-9 for a in range(3)]), k) for k, b in enumerate(leaves) if all(b[a][0] <= lo[a] + 1e-5 and hi[a] - 1e-5 <= b[a][1] for a in range(3))]
        if fit:
            per[min(fit)[1]] += 1; refs += 1
    return dict(n=n, nodes=len(W), slots=len(leaves), assigned=refs, per=sorted(per), exact=refs == n and min(per) > 0)


def shapes(raw):
    for n in PARS:
        s = shape(raw, n)
        print(n, 'nodes', s['nodes'], 'leaf slots', s['slots'], 'per leaf', s['per'] if len(s['per']) <= 14 else (min(s['per']), max(s['per'])), '' if s['exact'] else 'NOT EXACT')


def run(raw, st_, warps, names):
    for name in names:
        o = T2.stamp(raw, 's%d_w%d_%s' % (st_, warps, name.replace(':', '')))
        rep = ['--warps', str(warps), '--repeat', '30' if st_ else '2']
        m = re.fullmatch(r'c(\d+)_(\d+)', name)
        if m:
            t = chain(int(m[1]), int(m[2]))
            g = json.load(open(TOP + '/geom.json'))
            f = '%s/%s.patch' % (TOP, name)
            open(f, 'wb').write(trees.patch_file(t, g['root_off'], g['rec_off']))
            j, log = go(TOP + '/cust/setup3_s%d' % st_, o, 'file:' + TOP + '/ray.bin', ['--aabb', '--scene', T2.SCENE, '--gas-patch', f, '--dump-gas', o[:-5] + '.gas'] + rep)
            trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), t)
            assert all(x[0] == 0 for x in j['islog']), 'OptiX called an intersection: the ray is not missing every leaf'
        else:
            j, log = go(TOP + '/tri/setup3_s%d' % st_, o, 't2', ['--scene', name] + rep)
        if 'ttu_one: no error' not in log:
            sys.exit('STOP: ' + o)
        print(name, 'stage', st_, 'warps', warps, 'ok', flush=True)


def stats(path):
    j = json.load(open(path))
    L = j['launches'][1:]
    w = j['warps']
    return dict(lat=st.median([e - s for l in L for s, e in l['warp_clk']]), rpc=st.median([(max(e for _, e in l['warp_clk']) - min(s for s, _ in l['warp_clk'])) / (32 * w) for l in L]), w=w)


def fit(raw):
    def get(name, w):
        return stats(sorted(glob.glob('%s/s1_w%d_%s_2*.json' % (raw, w, name.replace(':', ''))))[-1])
    out = {}
    for w, key, label in ((1, 'lat', 'latency, one warp (cycles per session)'), (32, 'rpc', 'throughput, 32 warps (cycles per ray per SM)')):
        print('\n== ' + label)
        V = {(n, m): get('c%d_%d' % (n, m), w)[key] for n, m in CHAINS}
        per = {}
        print('N    M=4      M=8      M=16    | per node (slope)  intercept')
        for n in range(1, 13):
            m = np.array([4, 8, 16]); y = np.array([V[n, k] for k in m])
            slope, icpt = np.polyfit(m, y, 1); per[n] = slope
            print('%-3d %8.1f %8.1f %8.1f | %8.2f %8.1f' % (n, *y, slope, icpt))
        x = np.arange(1, 13); y = np.array([per[n] for n in x])
        s, i = np.polyfit(x, y, 1)
        steps = np.array([int(np.ceil(n / 3)) for n in x]); s3, i3 = np.polyfit(steps, y, 1)
        print('per node vs used slots N: linear %.2f + %.3f N (max residual %.2f) | steps of three %.2f + %.2f ceil(N/3) (max residual %.2f)' % (i, s, np.abs(y - i - s * x).max(), i3, s3, np.abs(y - i3 - s3 * steps).max()))
        T = []
        for n in PARS:
            h = shape(raw, n)
            if h['exact']:
                try:
                    T.append((n, h['nodes'], h['slots'], get('par:%d:s' % n, w)[key]))
                except IndexError:
                    pass
        A = np.array([[1, a[1], a[2], a[0]] for a in T], float); b = np.array([a[3] for a in T])
        c = np.linalg.lstsq(A, b, rcond=None)[0]
        res = b - A.dot(c)
        print('triangle scenes (%d, par:N:s): %.1f + %.2f per node + %.2f per leaf slot + %.3f per triangle; max residual %.1f (%.0f percent)' % (len(T), *c, np.abs(res).max(), 100 * np.abs(res / b).max()))
        f67 = np.array([934 + 343 * a[1] + 113 * a[2] + 52 * a[0] for a in T]); f194 = np.array([4.7 + 1.34 * a[1] + 0.06 * a[2] + 0.674 * a[0] for a in T])
        ref = f67 if w == 1 else f194
        print('   against %s: measured / predicted median %.2f, range %.2f to %.2f' % ('F67' if w == 1 else 'F194', np.median(b / ref), (b / ref).min(), (b / ref).max()))
        one = [(a[0], a[3]) for a in T if a[2] == 1]
        if len(one) > 1:
            k, q = np.polyfit(*zip(*one), 1)
            print('   scenes with ONE leaf slot (only triangles vary, %d scenes, %d to %d): %.2f per triangle' % (len(one), one[0][0], one[-1][0], k))
        by = {}
        for a in T:
            by.setdefault((a[1], a[2]), []).append((a[0], a[3]))
        for k2, v in sorted(by.items()):
            if len(v) >= 3 and v[-1][0] > v[0][0]:
                print('   fixed nodes %d, leaf slots %d, triangles %d to %d (%d scenes): %.3f per triangle' % (*k2, v[0][0], v[-1][0], len(v), np.polyfit(*zip(*v), 1)[0]))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'dumps':
            dumps(raw)
        elif cmd == 'shapes':
            shapes(raw)
        elif cmd == 'fit':
            fit(raw)
        else:
            run(raw, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
