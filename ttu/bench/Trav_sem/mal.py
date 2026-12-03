"""Driver for the approved malformed trees (predictions: model/predictions_trav_mal.md). OptiX only ever traverses the unedited dummy GAS
(setup3 --gas-patch-late); our own checked --emit --smfilter build; GPU 1.

    mal.py build                  host, PTX, stage 0 and 1 under /dev/shm/trav_mal, check_seq on both (no GPU run)
    mal.py geom RAWDIR            one --no-ttu run
    mal.py stage0 RAWDIR NAME..   no TTU instruction; late patch; GAS read back and byte checked
    mal.py stage1 RAWDIR LANES REPS NAME..   LANES 1 (one lane, ray 0) or 32; stops at the first fault, unfinished lane or bad record pointer
NAMES: the gap and outside trees of trees_mal.py, and c_depth2 / c_depth4 = well formed F520 trees run through the same late patch (control for stale nodes)."""
import json, os, shutil, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trees, trees_mal  # noqa: E402
sys.path.insert(0, HERE)
import run as T2  # noqa: E402

TOP = '/dev/shm/trav_mal'


def tree_and_rays(name):
    if name.startswith('c_'):
        return trees.all_trees()[name[2:]], trees.rays(), True, 'plain'
    if name.startswith('g_'):
        return trees_mal.gap_trees()[name], trees.rays(), True, 'plain'
    return trees_mal.outside_trees()[name], trees_mal.rays_out(), False, 'out'


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    host, ptx = TOP + '/setup3', TOP + '/setup3_dev.ptx'
    T2.sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', host, os.path.join(T2.S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
    T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', ptx, os.path.join(T2.S3, 'setup3_aabb_dev.cu')])
    open(TOP + '/words.txt', 'w').write(' '.join(T2.words_of('none')) + '\n')
    for stage in (0, 1):
        b = '%s/setup3_s%d' % (TOP, stage)
        T2.sh([T2.VENV, os.path.join(T2.S3, 'build_patch.py'), '--stage', str(stage), '--bin', host, '--emit', '--clock', '--smfilter', '--out', b])
        out = T2.sh([T2.VENV, os.path.join(T2.S3, 'check_seq.py'), b])
        assert 'ALL PASS' in out.strip().splitlines()[-1], out
        print('stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    open(TOP + '/rays_plain.bin', 'wb').write(trees.ray_bytes())
    open(TOP + '/rays_out.bin', 'wb').write(b''.join(struct.pack('<8f', *o, tmin, *d, tmax) for o, tmin, d, tmax in trees_mal.rays_out()))


def go(binp, rays, out, extra):
    import subprocess
    p = subprocess.run([T2.VENV, os.path.join(T2.S3, 'run.py'), binp, 'file:%s/rays_%s.bin' % (TOP, rays), 'zero', out, '--scene', T2.SCENE, '--aabb', '--warps', '1'] + extra,
                       capture_output=True, text=True, env=T2.ENV)
    log = p.stdout + p.stderr
    open(out[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log:
        sys.exit('STOP: run failed (%s)\n%s' % (out, log[-3000:]))
    return json.load(open(out))


def patch(name):
    g = json.load(open(TOP + '/geom.json'))
    f = '%s/%s.patch' % (TOP, name)
    open(f, 'wb').write(trees.patch_file(tree_and_rays(name)[0], g['root_off'], g['rec_off']))
    return f


def sequences(j, tree, lanes):
    """candidate labels per lane of the first traversal; None if a record pointer leaves our table"""
    recs = trees.compile_tree(tree)[1]
    base = int(j['gas'], 16) + 384
    out = []
    for words in j['cands'][0]['lanes'][:lanes]:
        seq = []
        for i in range(0, len(words), 13):
            a = words[i:i + 13]
            if a[0] == 0:
                continue
            off = ((((a[4] << 32) | a[3]) * 8) - base)
            n = a[2] & 63
            if a[2] >> 25 != 0x50 or off % 8 or not 0 <= off // 8 <= len(recs) - n:
                return None
            seq += recs[off // 8: off // 8 + n]
        out.append(seq)
    return out


def stage0(raw, names):
    for name in names:
        t, _, contain, rays = tree_and_rays(name)
        o = T2.stamp(raw, 's0_' + name)
        go(TOP + '/setup3_s0', rays, o, ['--gas-patch-late', patch(name), '--dump-gas', o[:-5] + '.gas'])
        trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), t, contain=contain)
        assert 'gas patched after the OptiX reference launch' in open(o[:-5] + '.log').read()
        print('%-12s stage 0 ok: GAS read back equals the intended tree (containment %s)' % (name, 'checked' if contain else 'broken on purpose'), flush=True)


def stage1(raw, lanes, reps, names):
    for name in names:
        t, R, contain, rays = tree_and_rays(name)
        o = T2.stamp(raw, 's1_%d_%s' % (lanes, name))
        extra = ['--gas-patch-late', patch(name), '--dump-gas', o[:-5] + '.gas', '--resume', '40', '--cands', str(reps)]
        if lanes == 1:
            extra += ['--active', '1', '--idle', 'mask']
        j = go(TOP + '/setup3_s1', rays, o, extra)
        trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), t, contain=contain)
        c = j['cands']
        fin = all(r['finished'] == 32 for r in c)   # masked lanes count as finished
        S = sequences(j, t, lanes)
        if j['cands_status'] != 'no error' or not fin or S is None:
            sys.exit('STOP: %s status %s, finished %s, pointers %s' % (name, j['cands_status'], fin, 'bad' if S is None else 'ok'))
        pred = [trees.predict(t, r) for r in R[:lanes]]
        print('%-12s %2d lane(s) x %3d: no error, all finished, identical %s, sequence = prediction %d / %d' %
              (name, lanes, reps, all(r['lanes'] == c[0]['lanes'] for r in c), sum(a == b for a, b in zip(S, pred)), lanes), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'geom':
            T2.TOP = TOP
            g = T2.stamp(raw, 'geom')
            go(TOP + '/setup3_s0', 'plain', g, ['--no-ttu', '--dump-gas', g[:-5] + '.gas'])
            d = open(g[:-5] + '.gas', 'rb').read()
            j = dict(root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0], size=len(d))
            json.dump(j, open(TOP + '/geom.json', 'w'))
            print(j)
        elif cmd == 'stage0':
            stage0(raw, sys.argv[3:])
        else:
            stage1(raw, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
