"""Trav_sem Phase 2 driver (predictions: model/predictions_trav_sem.md). Own encoder build only (build_patch --emit), checked by check_seq;
custom primitives in every leaf; hand built, well formed trees written into our own GAS (setup3 --gas-patch). GPU 1, run.py (idle check, timeout -k 2 30).

    run.py build                 host, device PTX, one build directory per ray flag variant under /dev/shm/trav (no GPU run)
    run.py geom RAWDIR           one --no-ttu run: root and record table offsets of the dummy GAS
    run.py stage0 RAWDIR         every tree: stage 0 binary (no TTU instruction); OptiX traverses the edited tree; GAS read back and checked
    run.py stage1 RAWDIR FLAG [REPS] [TREE...]   stage 1; stops at the first failure
Raw files are timestamped and never overwritten."""
import json, os, shutil, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trees  # noqa: E402

S3 = os.path.join(HERE, '..', '..', 'harness', 'setup3')
VENV = os.path.expanduser('~/eoss/.venv/bin/python')
TOP = '/dev/shm/trav'
SCENE = 'boxov:256'
FLAGS = ['none', 'TERMINATE', 'DISABLE_ANYHIT', 'ENFORCE_ANYHIT']
WORDS = os.path.join(HERE, '..', '..', '..', 'notes', 'flagenc', 'store_words_by_variant.txt')
ENV = dict(os.environ, TTU_GPU='1')
ENV.pop('CUDA_VISIBLE_DEVICES', None)
# smallest first
ORDER = ['n01', 'n02', 'n03', 'n04', 'n05', 'n06', 'n07', 'n09', 'n11', 'chain', 'one_leaf_inner', 'single_inner', 'runs', 'sibs8', 'sibs8r', 'sibs12',
         'span', 'ties', 'nested', 'random12', 'depth2', 'depth2s', 'mix', 'depth3', 'wide3', 'depth4', 'deep3w']


def sh(c, **kw):
    p = subprocess.run(c, capture_output=True, text=True, **kw)
    if p.returncode:
        sys.exit('FAILED %s\n%s\n%s' % (' '.join(c), p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout


def words_of(name):
    for l in open(WORDS):
        t = l.split()
        if t[0] == name:
            assert t[1] == 'True'   # P0 true path only
            return [x for x in t[2:] if x != '|']
    sys.exit('no words for ' + name)


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    host, ptx = TOP + '/setup3', TOP + '/setup3_dev.ptx'
    sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', host, os.path.join(S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
    sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', ptx, os.path.join(S3, 'setup3_aabb_dev.cu')])
    for v in FLAGS:
        d = os.path.join(TOP, v); os.makedirs(d, exist_ok=True)
        open(d + '/words.txt', 'w').write(' '.join(words_of(v)) + '\n'); shutil.copy(ptx, d)
        for stage in (0, 1):
            b = '%s/setup3_s%d' % (d, stage)
            sh([VENV, os.path.join(S3, 'build_patch.py'), '--stage', str(stage), '--bin', host, '--emit', '--clock', '--out', b])
            out = sh([VENV, os.path.join(S3, 'check_seq.py'), b])
            assert 'ALL PASS' in out.strip().splitlines()[-1], out
            print(v, 'stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    open(TOP + '/rays.bin', 'wb').write(trees.ray_bytes())


def run(binp, out, extra):
    p = subprocess.run([VENV, os.path.join(S3, 'run.py'), binp, 'file:' + TOP + '/rays.bin', 'zero', out, '--scene', SCENE, '--aabb', '--warps', '1'] + extra,
                       capture_output=True, text=True, env=ENV)
    log = p.stdout + p.stderr
    open(out[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log:
        sys.exit('STOP: run failed (%s)\n%s' % (out, log[-3000:]))
    return json.load(open(out))


def stamp(raw, name):
    return os.path.join(raw, '%s_%s.json' % (name, time.strftime('%Y%m%dT%H%M%S')))


def geom(raw):
    g = stamp(raw, 'geom')
    run(TOP + '/none/setup3_s0', g, ['--no-ttu', '--dump-gas', g[:-5] + '.gas'])
    d = open(g[:-5] + '.gas', 'rb').read()
    j = dict(root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0], size=len(d), nodes=struct.unpack_from('<I', d, 0x58)[0])
    json.dump(j, open(TOP + '/geom.json', 'w'))
    print(j)


def patch(name):
    g = json.load(open(TOP + '/geom.json'))
    f = '%s/%s.patch' % (TOP, name)
    open(f, 'wb').write(trees.patch_file(trees.all_trees()[name], g['root_off'], g['rec_off']))
    return f


def check_optix(j, name):
    """OptiX's own traversal of the edited tree: set of intersection calls = slab test set; report order agreement."""
    T = trees.all_trees()[name]
    pred = [trees.predict(T, r) for r in trees.rays()]
    got = [x[1:] for x in j['islog']]
    return sum(sorted(g) == sorted(p) for g, p in zip(got, pred)), sum(g == p for g, p in zip(got, pred))


def stage0(raw):
    for name in ORDER:
        o = stamp(raw, 's0_' + name)
        j = run(TOP + '/none/setup3_s0', o, ['--gas-patch', patch(name), '--dump-gas', o[:-5] + '.gas'])
        trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), trees.all_trees()[name])
        s, q = check_optix(j, name)
        print('%-16s well formed; OptiX: candidate set = slab test on %d of 32 rays, order = prediction on %d of 32' % (name, s, q), flush=True)
        if s != 32:
            sys.exit('STOP: OptiX candidate set differs from the slab test')


def stage1(raw, flag, reps, names):
    for name in names or ORDER:
        o = stamp(raw, 's1_%s_%s' % (flag, name))
        j = run('%s/%s/setup3_s1' % (TOP, flag), o, ['--gas-patch', patch(name), '--dump-gas', o[:-5] + '.gas', '--resume', '60', '--cands', str(reps)])
        trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), trees.all_trees()[name])
        c = j['cands']
        fin = all(r['finished'] == 32 for r in c)
        print('%-8s %-16s status %s, %d traversals, all lanes finished %s, all traversals identical %s' %
              (flag, name, j['cands_status'], len(c), fin, all(r['lanes'] == c[0]['lanes'] for r in c)), flush=True)
        if j['cands_status'] != 'no error' or not fin:
            sys.exit('STOP')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'geom':
            geom(raw)
        elif cmd == 'stage0':
            stage0(raw)
        else:
            stage1(raw, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 100, sys.argv[5:])
