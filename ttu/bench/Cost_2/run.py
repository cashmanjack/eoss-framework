"""Which node cost is which (predictions: model/predictions_cost2.md). Chains and stars of custom primitive nodes, no hit, same ray on every lane, 1 warp.

    run.py build                 under /dev/shm/cost2: cold (single session) and warm (--twice: the second session is timed) checked builds (no GPU run)
    run.py geom RAW
    run.py go RAW STAGE STATE NAME...   STATE = cold | warm | flush (cold build, 256 MB read before every launch); NAME = c<N>_<M> | star<K>
    run.py fit RAW"""
import glob, json, os, re, statistics as st, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
C1 = os.path.join(HERE, '..', 'Cost_1'); SEM = os.path.join(HERE, '..', 'Trav_sem')
sys.path.insert(0, SEM)
import trees  # noqa: E402
sys.path.insert(0, SEM)
import run as T2  # noqa: E402
from trees import Leaf, Node  # noqa: E402
import importlib.util
spec = importlib.util.spec_from_file_location('cost1', os.path.join(C1, 'run.py')); K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)

TOP = '/dev/shm/cost2'
CHAINS = ['c%d_%d' % (n, m) for n in (1, 12) for m in (4, 8, 16)]
STARS = ['star%d' % k for k in range(1, 13)]
BUILDS = {'cold': ['--remap', '--compact-out', '--clock'], 'warm': ['--remap', '--compact-out', '--twice', '--clock']}


def star(k):
    """Root with k child nodes, all entered by the ray; each holds one leaf box the ray misses."""
    def child(i):
        x = 20 + 18 * i
        return Node(Leaf(((x, x + 6), (220, 230), (96, 160)), i), box=((x, x + 12), (96, 230), (96, 160)))
    return Node(*[child(i) for i in range(k)])


def tree(name):
    m = re.fullmatch(r'c(\d+)_(\d+)', name)
    return K.chain(int(m[1]), int(m[2])) if m else star(int(name[4:]))


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    host = TOP + '/setup3'
    T2.sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', host, os.path.join(T2.S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
    T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', os.path.join(T2.S3, 'setup3_aabb_dev.cu')])
    open(TOP + '/words.txt', 'w').write(' '.join(T2.words_of('none')) + '\n')
    for state, flags in BUILDS.items():
        for stage in (0, 1):
            b = '%s/%s_s%d' % (TOP, state, stage)
            T2.sh([T2.VENV, os.path.join(T2.S3, 'build_patch.py'), '--stage', str(stage), '--bin', host, '--out', b] + flags)
            out = T2.sh([T2.VENV, os.path.join(T2.S3, 'check_seq.py'), b])
            assert 'ALL PASS' in out.strip().splitlines()[-1], out
            print(state, 'stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    open(TOP + '/ray.bin', 'wb').write(struct.pack('<8f', *K.RAY[0], K.RAY[1], *K.RAY[2], K.RAY[3]) * 32)


def go(raw, st_, state, names):
    g = json.load(open(TOP + '/geom.json'))
    for name in names:
        o = T2.stamp(raw, 's%d_%s_%s' % (st_, state, name))
        t = tree(name)
        f = '%s/%s.patch' % (TOP, name)
        open(f, 'wb').write(trees.patch_file(t, g['root_off'], g['rec_off']))
        extra = ['--aabb', '--scene', T2.SCENE, '--gas-patch', f, '--dump-gas', o[:-5] + '.gas', '--warps', '1', '--repeat', '30' if st_ else '2']
        if state == 'flush':
            extra += ['--flush', '256']
        j, log = K.go('%s/%s_s%d' % (TOP, 'cold' if state == 'flush' else state, st_), o, 'file:' + TOP + '/ray.bin', extra)
        trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), t)
        assert all(x[0] == 0 for x in j['islog']), 'the ray is not missing every leaf'
        if 'ttu_one: no error' not in log:
            sys.exit('STOP: ' + o)
        print(name, state, 'stage', st_, 'ok', flush=True)


def fit(raw):
    def lat(state, name):
        j = json.load(open(sorted(glob.glob('%s/s1_%s_%s_2*.json' % (raw, state, name)))[-1]))
        return st.median([e - s for l in j['launches'][1:] for s, e in l['warp_clk']])
    for state in ('cold', 'warm', 'flush'):
        print('\n== ' + state)
        for n in (1, 12):
            y = [lat(state, 'c%d_%d' % (n, m)) for m in (4, 8, 16)]
            k, q = np.polyfit([4, 8, 16], y, 1)
            print('chain %2d slots: M=4 %.0f, M=8 %.0f, M=16 %.0f | %.1f per node, intercept %.0f' % (n, *y, k, q))
        y = [lat(state, 'star%d' % k) for k in range(1, 13)]
        k, q = np.polyfit(range(1, 13), y, 1)
        print('star K=1..12: %s | %.1f per sibling node (steps %s), intercept %.0f' % ([int(v) for v in y], k, [int(b - a) for a, b in zip(y, y[1:])], q))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'geom':
            o = T2.stamp(raw, 'geom')
            K.go(TOP + '/cold_s0', o, 'file:' + TOP + '/ray.bin', ['--aabb', '--scene', T2.SCENE, '--warps', '1', '--no-ttu', '--dump-gas', o[:-5] + '.gas'])
            d = open(o[:-5] + '.gas', 'rb').read()
            j = dict(root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0]); json.dump(j, open(TOP + '/geom.json', 'w')); print(j)
        elif cmd == 'go':
            go(raw, int(sys.argv[3]), sys.argv[4], sys.argv[5:])
        else:
            fit(raw)
