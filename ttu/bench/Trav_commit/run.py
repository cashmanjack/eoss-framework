"""Committed hits on unedited OptiX triangle structures (predictions: model/predictions_trav_commit.md). Own checked --emit --clock build, GPU 1.

    run.py build                          host, PTX, stage 0 / 1, one directory per flag word set under /dev/shm/tcm (no GPU run)
    run.py dumps RAW                      --no-ttu per scene: GAS and triangles
    run.py go RAW STAGE FLAG GEOM COMMIT LANES SCENE...   GEOM = opaque | nonop; COMMIT = none | near | fix:T; LANES = 1 | 32
    run.py shape RAW SCENE...             CPU: leaf slots of each scene's structure and the leaf of every triangle"""
import glob, json, math, os, shutil, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEM = os.path.join(HERE, '..', 'Trav_sem')
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5'))
import gas  # noqa: E402
sys.path.insert(0, SEM)
import run as T2  # noqa: E402

TOP = '/dev/shm/tcm'
FLAGS = ['none', 'TERMINATE', 'DISABLE_ANYHIT', 'ENFORCE_ANYHIT', 'CULL_BACK', 'CULL_FRONT', 'CULL_OPAQUE', 'CULL_NON_OPAQUE', 'mask0']
SCENES = ['clus:16', 'layers:1:8', 'layers:1:64']


def rays(scene):
    """32 rays that go through every triangle on the axis: 16 along +z from below, 16 along -z from above."""
    cx, cy, j = (0.0, 0.0, 0.004) if scene.startswith('clus') else (0.0, -0.2667, 0.05)
    top = 12.0 if scene.startswith('clus') else 0.5 * int(scene.split(':')[2]) + 1.0
    R = []
    for i in range(32):
        x, y = cx + j * ((i % 4) - 1.5), cy + j * ((i // 4 % 4) - 1.5)
        s = 1.0 if i < 16 else -1.0
        R.append(((x, y, -1.0 if s > 0 else top), 0.0, (0.0, 0.0, s), 1e16))
    return R


def build():
    os.makedirs(TOP, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    host, ptx = TOP + '/setup3', TOP + '/setup3_dev.ptx'
    T2.sh(['nvcc', '-O2', '-arch=sm_89', inc, '-o', host, os.path.join(T2.S3, 'setup3.cu'), '-lcuda', '-lnvidia-ml'])
    T2.sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', ptx, os.path.join(T2.S3, 'setup3_dev.cu')])
    base = {}
    for stage in (0, 1):
        b = '%s/setup3_s%d' % (TOP, stage)
        T2.sh([T2.VENV, os.path.join(T2.S3, 'build_patch.py'), '--stage', str(stage), '--bin', host, '--emit', '--clock', '--smfilter', '--out', b])
        out = T2.sh([T2.VENV, os.path.join(T2.S3, 'check_seq.py'), b])
        assert 'ALL PASS' in out.strip().splitlines()[-1], out
        print('stage', stage, 'check_seq ALL PASS', open(b + '.checked').read().strip()[:16])
    for f in FLAGS:
        d = os.path.join(TOP, f); os.makedirs(d, exist_ok=True)
        open(d + '/words.txt', 'w').write(' '.join(T2.words_of(f)) + '\n'); shutil.copy(ptx, d)
        for x in glob.glob(TOP + '/setup3_s*'):
            shutil.copy(x, d)
    for s in SCENES:
        open('%s/rays_%s.bin' % (TOP, s.replace(':', '_')), 'wb').write(b''.join(struct.pack('<8f', *o, tmin, *d, tmax) for o, tmin, d, tmax in rays(s)))


def go(binp, scene, out, extra):
    import subprocess
    p = subprocess.run([T2.VENV, os.path.join(T2.S3, 'run.py'), binp, 'file:%s/rays_%s.bin' % (TOP, scene.replace(':', '_')), 'zero', out, '--scene', scene, '--warps', '1'] + extra,
                       capture_output=True, text=True, env=T2.ENV)
    log = p.stdout + p.stderr
    open(out[:-5] + '.log', 'x').write(log)
    if p.returncode or '\nexit 0' not in log:
        sys.exit('STOP: run failed (%s)\n%s' % (out, log[-3000:]))
    return json.load(open(out))


def dumps(raw):
    for s in SCENES:
        for geom in ('opaque', 'nonop'):
            o = T2.stamp(raw, 'dump_%s_%s' % (geom, s.replace(':', '_')))
            go(TOP + '/none/setup3_s0', s, o, ['--no-ttu', '--dump-gas', o[:-5] + '.gas', '--dump-tris', o[:-5] + '.tris'] + (['--gopaque'] if geom == 'opaque' else []))
            print(geom, s, 'dumped')


def latest(raw, pat):
    return sorted(glob.glob('%s/%s_2*.json' % (raw, pat)))[-1]


def tree(raw, geom, scene):
    """-> (triangles (n,3,3), root node as nested list of (slot, box, child)), child = list of triangle indices for a leaf slot. A triangle goes to the
    smallest leaf box that contains it (the leaf block format is not decoded): an assignment by containment, not read from the structure."""
    f = latest(raw, 'dump_%s_%s' % (geom, scene.replace(':', '_')))[:-5]
    d = open(f + '.gas', 'rb').read()
    tris = np.fromfile(f + '.tris', '<f4').reshape(-1, 3, 3)
    leaves = []

    def rec(off):
        out = []
        for s, kind, child, box in gas.slots(d, off):
            if kind == 'node':
                out.append((s, box, rec(child)))
            else:
                L = ['leaf', []]
                leaves.append((box, L[1]))
                out.append((s, box, L))
        return out
    root = rec(struct.unpack_from('<Q', d, 0x20)[0])
    for i, t in enumerate(tris):
        lo, hi = t.min(0), t.max(0)
        fit = [(np.prod([b[a][1] - b[a][0] + 1e-9 for a in range(3)]), k) for k, (b, _) in enumerate(leaves) if all(b[a][0] <= lo[a] + 1e-6 and hi[a] - 1e-6 <= b[a][1] for a in range(3))]
        assert fit, 'triangle %d in no leaf box' % i
        leaves[min(fit)[1]][1].append(i)
    return tris, root


def entry(box, ray):
    o, tmin, d, tmax = ray
    tn, tf = tmin, tmax
    for a in range(3):
        lo, hi = box[a]
        if d[a] == 0:
            if not lo <= o[a] <= hi:
                return None
            continue
        t0, t1 = sorted(((lo - o[a]) / d[a], (hi - o[a]) / d[a]))
        tn, tf = max(tn, t0), min(tf, t1)
    return tn if tn <= tf else None


def tri_t(t, ray):
    o, _, d, _ = ray
    o, d = np.array(o), np.array(d)
    e1, e2 = t[1] - t[0], t[2] - t[0]
    p = np.cross(d, e2); det = e1.dot(p)
    if abs(det) < 1e-12:
        return None
    s = o - t[0]; u = s.dot(p) / det; q = np.cross(s, e1); v = d.dot(q) / det
    if u < 0 or v < 0 or u + v > 1:
        return None
    x = e2.dot(q) / det
    return (float(x), det > 0) if x > 0 else None


def order(root, tris, ray, commit):
    """The F520 rule on the triangle structure: depth first, entry then slot; a box entered after tmax is skipped. -> [(leaf id, [(prim, t)])] visited,
    with tmax updated per commit after each reported triangle. Triangles inside one leaf are taken in index order (order inside a leaf is not predicted)."""
    state = dict(tmax=ray[3], k=0)
    out = []

    def rec(node):
        if isinstance(node, list) and node and node[0] == 'leaf':
            got = []
            for i in node[1]:
                h = tri_t(tris[i], ray)
                if h and h[0] < state['tmax']:
                    got.append((i, h[0]))
                    if commit == 'near':
                        state['tmax'] = h[0]
                    elif commit.startswith('fix:'):
                        state['tmax'] = float(commit[4:])
            if got:
                out.append(got)
            return
        kids = [(entry(b, (ray[0], ray[1], ray[2], ray[3])), s, c) for s, b, c in node]
        for e, _, c in sorted((k for k in kids if k[0] is not None), key=lambda x: x[:2]):
            if e <= state['tmax']:
                rec(c)
    rec(root)
    return out


def shape(raw, scenes):
    for s in scenes:
        for geom in ('opaque', 'nonop'):
            tris, root = tree(raw, geom, s)

            def show(n, ind):
                for sl, b, c in n:
                    if c and c[0] == 'leaf':
                        print('%s slot %2d leaf z [%.3f, %.3f] triangles %s' % (ind, sl, *b[2], c[1]))
                    else:
                        print('%s slot %2d node z [%.3f, %.3f]' % (ind, sl, *b[2])); show(c, ind + '    ')
            print(geom, s, len(tris), 'triangles'); show(root, '  ') if geom == 'nonop' or len(tris) < 20 else None


def answers(j):
    n = j['cand_stride']
    out = []
    for w in j['cands'][0]['lanes']:
        A = []
        for i in range(0, len(w), n):
            a = w[i:i + n]
            A.append(dict(hit=a[0], prim=a[3] & 0x1fffffff, t=struct.unpack('<f', struct.pack('<I', a[4] & 0x7fffffff))[0], cand=a[4] >> 31,
                          pend=int(any(a[5:13])), cyc=((a[15] | a[16] << 32) - (a[13] | a[14] << 32)) if n >= 17 else None))
        out.append(A)
    return out


def stage(raw, st, flag, geom, commit, lanes, scenes):
    for s in scenes:
        o = T2.stamp(raw, 's%s_%s_%s_%s_%d_%s' % (st, flag, geom, commit.replace(':', ''), lanes, s.replace(':', '_')))
        extra = ['--resume', '80', '--cands', '1' if lanes == 1 else '10', '--commit', commit] + (['--gopaque'] if geom == 'opaque' else [])
        if lanes == 1:
            extra += ['--active', '1', '--idle', 'mask']
        j = go('%s/%s/setup3_s%s' % (TOP, flag, st), s, o, extra)
        if st == '0':
            print('stage 0 ok', flag, geom, s); continue
        c = j['cands']
        A = answers(j)[:lanes]
        if j['cands_status'] != 'no error' or not all(r['finished'] == 32 for r in c):
            sys.exit('STOP: %s %s %s' % (o, j['cands_status'], c[0]['finished']))
        # primitive and t sequences must repeat; clocks differ from run to run
        same = all([[a[:] for a in zip(*[iter(w)] * j['cand_stride'])] and [w[k:k + 13] for k in range(0, len(w), j['cand_stride'])] for w in r['lanes']] ==
                   [[w[k:k + 13] for k in range(0, len(w), j['cand_stride'])] for w in c[0]['lanes']] for r in c)
        h = [[(a['prim'], round(a['t'], 3), a['cand']) for a in L if a['hit']] for L in A]
        print('%-15s %-6s %-8s %-12s %2d lane(s): repeat identical %s; lane0 (prim, t, cand) %s%s' % (flag, geom, commit, s, lanes, same, h[0][:20],
              ('; lane16 %s' % h[16][:20]) if lanes == 32 else ''), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'dumps':
            dumps(raw)
        elif cmd == 'shape':
            shape(raw, sys.argv[3:])
        else:
            stage(raw, *sys.argv[3:7], int(sys.argv[7]), sys.argv[8:])
