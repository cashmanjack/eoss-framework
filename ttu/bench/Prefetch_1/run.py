"""F728 (predictions model/predictions_prefetch.md): does the RT unit prefetch? RTX 6000 Ada GPU 1, one warp, one identical ray in all 32 lanes, L2 flushed (256 MB) before every launch.
After each launch setup3 --probe times one L1 bypassing load of every 32 byte sector of the BVH (two passes: the second is the warm control). Stage 0 builds (no traversal) are the cold control.
Own encoder builds (build_patch --emit --clock). Scenes: tri = grid:2500 triangles; chain = custom primitive GAS boxov:4096 with a hand written chain of D nodes (setup3 --aabb --gas-patch), child 128 B or 4096 B after its parent.
Raw /dev/shm/f727/pf (timestamped, never overwritten; BVH dumps are OptiX data: private).
    /usr/bin/python3 run.py build | geom | gate | small | tri | chain      (set -o pipefail; never piped)"""
import json, os, shutil, struct, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S3 = os.path.join(HERE, '..', '..', 'harness', 'setup3')
sys.path.insert(0, os.path.join(HERE, '..', '..', 'config')); import stagegate  # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..', 'BVH_5')); import gas  # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); import trees  # noqa: E402
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); WRAP = os.path.join(S3, 'run.py')
TOP = '/dev/shm/f727'; RAW = TOP + '/pf'; B = TOP + '/pfb'
ENV = dict(os.environ, TTU_GPU='1', CUDA_HOME=os.path.expanduser('~/opt/cuda-12.8')); ENV.pop('CUDA_VISIBLE_DEVICES', None)
ENV['PATH'] = ENV['CUDA_HOME'] + '/bin:' + ENV['PATH']; ENV['LD_LIBRARY_PATH'] = ENV['CUDA_HOME'] + '/lib64:' + ENV.get('LD_LIBRARY_PATH', '')
SCENE = {'tri': 'grid:2500', 'chain': 'boxov:4096'}; REPS = 20; L2_MAX = 720   # probe latency below this = L2: set from the first controls (warm 516 to 632 cycles, cold 830 and up)


def stamp(): return time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (time.time_ns() // 1000 % 1000000)
def bpath(sc, s): return '%s/%s/s%d' % (B, sc, s)
def sh(c, **kw): return subprocess.run(c, capture_output=True, text=True, env=ENV, **kw)


def build():
    os.makedirs(RAW, exist_ok=True)
    for sc in SCENE:
        d = '%s/%s' % (B, sc); os.makedirs(d, exist_ok=True)
        shutil.copy(TOP + '/h/words.txt', d + '/words.txt')
        if sc == 'tri': shutil.copy(TOP + '/h/setup3_dev.ptx', d + '/setup3_dev.ptx')
        else:
            p = sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', '-I' + os.path.expanduser('~/optix_sdk/include'), '-o', d + '/setup3_dev.ptx', S3 + '/setup3_aabb_dev.cu'])
            if p.returncode: sys.exit(p.stderr)
        for s in (0, 1):
            out = bpath(sc, s)
            p = sh([VENV, S3 + '/build_patch.py', '--stage', str(s), '--bin', TOP + '/h/setup3', '--emit', '--clock', '--out', out])
            if p.returncode: sys.exit(p.stdout + p.stderr)
            c = sh([VENV, S3 + '/check_seq.py', out])
            if 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
            print('built', out, 'check_seq ALL PASS', flush=True)


def rayfile(x, y, z=-1., d=(0., 0., 1.)):
    f = '%s/ray_%s.bin' % (RAW, '_'.join('%.5f' % v for v in (x, y, z)) + ''.join('%d' % v for v in d))
    if not os.path.exists(f): np.tile(np.array([x, y, z, 0., *d, 1e16], np.float32), (32, 1)).tofile(f)
    return f


def launch(sc, s, ray, label, extra, scene_extra):
    smi = sh(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'])
    if smi.returncode or smi.stdout.strip(): sys.exit('STOP: GPU not empty: %r' % smi.stdout)
    out = '%s/%s_s%d_%s.json' % (RAW, label, s, stamp()); assert not os.path.exists(out)
    p = sh([sys.executable, WRAP, bpath(sc, s), 'file:' + ray, 'zero', out, '--scene', SCENE[sc], '--warps', '1'] + scene_extra + extra, timeout=120)
    if p.returncode or 'no error' not in p.stdout and '--no-ttu' not in extra: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    return json.load(open(out)), out


# ---------------- geometry ----------------
def geom():
    out = {}
    for sc in SCENE:
        g = '%s/geom_%s_%s.gas' % (RAW, sc, stamp()); tris = g[:-4] + '.tris'
        launch(sc, 0, rayfile(5., 5.), 'geom_' + sc, ['--no-ttu', '--dump-gas', g, '--dump-tris', tris], ['--aabb'] if sc == 'chain' else [])
        d = open(g, 'rb').read()
        out[sc] = dict(gas=g, tris=tris, size=len(d), root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0], leaf_off=struct.unpack_from('<Q', d, 0x10)[0], nodes=struct.unpack_from('<I', d, 0x58)[0])
        print(sc, out[sc])
    json.dump(out, open(RAW + '/geom.json', 'w'))


# ---------------- CPU walk of a triangle GAS: what a +z ray at (x, y) enters ----------------
def leaf_slots(d, n):
    """[(box, [block offsets])] of the node's leaf slots (F680: +0x10 first block, +0x14 bits 24..27 first triangle, byte 7: bits 0..2 blocks advanced, 3..6 end triangle, 15 = used up)."""
    w10 = struct.unpack_from('<i', d, n + 0x10)[0]; ct = (struct.unpack_from('<I', d, n + 0x14)[0] >> 24) & 15; cb = n + w10; out = []
    for s, kind, b7, box in gas.slots(d, n):
        if kind != 'leaf': continue
        eb = cb + 128 * (b7 & 7); et = (b7 >> 3) & 15
        if et == 15: eb += 128; et = 0
        out.append((box, list(range(cb, eb, 128)) + ([eb] if et > 0 else []))); cb, ct = eb, et
    return out


def walk(d, x, y):
    """-> (node offsets entered, leaf block offsets of entered leaf slots, nodes entered that have leaf slots but none entered)."""
    inside = lambda b: b[0][0] <= x <= b[0][1] and b[1][0] <= y <= b[1][1]
    root = struct.unpack_from('<Q', d, 0x20)[0]; nodes, blocks, bare, st = [], set(), [], [root]
    while st:
        n = st.pop(); nodes.append(n)
        for s, kind, child, box in gas.slots(d, n):
            if kind == 'node' and inside(box): st.append(child)
        ls = leaf_slots(d, n); hit = [bl for box, bl in ls if inside(box)]
        for bl in hit: blocks |= set(bl)
        if ls and not hit: bare.append(n)
    return sorted(nodes), sorted(blocks), bare


def pick_rays(d, tris):
    T = np.fromfile(tris, np.float32).reshape(-1, 3, 3)
    def tri_hit(x, y, m):
        a, b, c = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]; p = np.array([x, y])
        cr = lambda u, v: (v[:, 0] - u[:, 0]) * (p[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (p[0] - u[:, 0])
        s = np.stack([cr(a, b) / np.linalg.norm(b - a, axis=1), cr(b, c) / np.linalg.norm(c - b, axis=1), cr(c, a) / np.linalg.norm(a - c, axis=1)])
        inn = (s > m).all(0) | (s < -m).all(0); near = (s > -m).all(0) | (s < m).all(0)
        return int(inn.sum()), int(near.sum())
    def stable(x, y, e=0.002):
        w = walk(d, x, y)
        return w if all(walk(d, x + i, y + j) == w for i in (-e, e) for j in (-e, e)) else None
    pick = {'R0': (5.0, 5.0)}
    rng = np.random.default_rng(7)
    for _ in range(40000):
        if len(pick) == 4: break
        x, y = rng.uniform(-1.1, 1.1, 2); w = stable(x, y)
        if w is None: continue
        nodes, blocks, bare = w
        if len(nodes) < 3: continue
        inn, near = tri_hit(x, y, 0.001)
        if blocks and inn == 1 and near == 1 and 'R1' not in pick: pick['R1'] = (x, y)
        elif blocks and near == 0 and 'R2' not in pick: pick['R2'] = (x, y)
        elif not blocks and bare and near == 0 and 'R3' not in pick: pick['R3'] = (x, y)
    return pick


# ---------------- probe analysis ----------------
def read_probe(f):
    a = np.fromfile(f, np.uint32); out = []; i = 0
    while i < len(a):
        n, first = a[i], a[i + 1]; out.append((int(first), a[i + 2:i + 2 + n].astype(np.int64))); i += 2 + n
    return out   # alternating: cold pass, warm control pass


def residency(f):
    """fraction of launches in which each sector was L2 resident (first probe of each pass excluded), and the two control numbers."""
    recs = read_probe(f); cold = recs[0::2]; warm = recs[1::2]; n = len(cold[0][1])
    hit = np.zeros(n); cnt = np.zeros(n)
    for first, lat in cold:
        m = np.ones(n, bool); m[first] = False; hit += m & (lat < L2_MAX); cnt += m
    w = np.concatenate([np.delete(l, fi) for fi, l in warm]); c = np.concatenate([np.delete(l, fi) for fi, l in cold])
    return hit / np.maximum(cnt, 1), dict(warm_med=float(np.median(w)), warm_frac_l2=float((w < L2_MAX).mean()), cold_med=float(np.median(c)), launches=len(cold))


def gate():
    g = json.load(open(RAW + '/geom.json'))
    d = open(g['tri']['gas'], 'rb').read(); pick = pick_rays(d, g['tri']['tris'])
    json.dump(pick, open(RAW + '/rays.json', 'w'))
    cases = [(bpath('tri', 0), ['file:' + rayfile(*pick[k]), 'zero', '%s/gate_tri_%s_%s.json' % (RAW, k, stamp()), '--scene', SCENE['tri'], '--warps', '1']) for k in ('R1', 'R0')]
    print('gate tri', stagegate.suite(bpath('tri', 1), cases, WRAP, env=ENV), 'stage 0 cases passed')
    cases = [(bpath('chain', 0), ['file:' + rayfile(-10., y, 0., (1., 0., 0.)), 'zero', '%s/gate_chain_%s_%s.json' % (RAW, k, stamp()), '--scene', SCENE['chain'], '--warps', '1', '--aabb', '--gas-patch', patch(8, 32, k)])
             for k, y in (('hit', 0.), ('miss', 0.))]
    print('gate chain', stagegate.suite(bpath('chain', 1), cases, WRAP, env=ENV), 'stage 0 cases passed')


# ---------------- (b) triangle residency ----------------
def tri_run(label, k, pick, s, reps):
    t = stamp(); pf, gf = '%s/%s_%s.probe' % (RAW, label, t), '%s/%s_%s.gas' % (RAW, label, t)
    j, out = launch('tri', s, rayfile(*pick[k]), label, ['--flush', '256', '--repeat', str(reps), '--probe', pf, '--dump-gas', gf], [])
    d = open(gf, 'rb').read(); nodes, blocks, bare = walk(d, *pick[k]); res, ctl = residency(pf)
    ref = j['ref'][0]; wo = j['warp_out'][0]
    if s == 1 and (wo[3] != ref['hit'] or (ref['hit'] and (wo[44] & 0x1fffffff) != ref['prim'])): sys.exit('STOP %s: unit differs from OptiX (%s %s vs %s)' % (label, wo[3], wo[44], ref))
    cyc = [l['per_block'][0]['warp_clk'][0] for l in j['launches']]
    root = struct.unpack_from('<Q', d, 0x20)[0]; leaf = struct.unpack_from('<Q', d, 0x10)[0]; nn = struct.unpack_from('<I', d, 0x58)[0]
    rb = lambda o: [round(float(v), 2) for v in res[o // 32:o // 32 + 4]]
    allnodes = [root + 128 * i for i in range(nn)]; lblocks = list(range(leaf, len(d) - 127, 128))
    full = lambda o: res[o // 32:o // 32 + 4].min() > 0.5; any_ = lambda o: res[o // 32:o // 32 + 4].max() > 0.5
    w = walk(d, *pick[k])
    r = dict(ray=k, xy=pick[k], stage=s, hit=ref['hit'], control=ctl, cycles_med=float(np.median([e - st for st, e in cyc])),
             visited_nodes=len(nodes), visited_nodes_whole=sum(full(o) for o in nodes), visited_node_sectors=[rb(o) for o in nodes],
             other_nodes=len(allnodes) - len(nodes), other_nodes_resident=[(o - root) // 128 for o in allnodes if o not in nodes and any_(o)],
             expected_blocks=len(blocks), expected_blocks_resident=sum(any_(o) for o in blocks), expected_block_sectors=[rb(o) for o in blocks],
             other_leaf_blocks=len(lblocks) - len(blocks), other_leaf_blocks_resident=[(o - leaf) // 128 for o in lblocks if o not in blocks and any_(o)],
             bare_nodes=len(bare), bare_node_first_block_resident=[bool(any_(n + struct.unpack_from('<i', d, n + 0x10)[0])) for n in bare],
             bare_node_first_block_is_other_expected=[(n + struct.unpack_from('<i', d, n + 0x10)[0]) in blocks for n in bare],
             header_sectors=[round(float(v), 2) for v in res[:root // 32]], raw=out, probe=pf, gas=gf)
    return r


# ---------------- (a) chain ----------------
def chain_tree_bytes(D, stride, variant):
    """D nodes; node i at index stride*i; one child each; the last node holds one leaf slot. Grid faces as trees.py (world = -8 + k/16); the ray runs along +x at y = z = 0 (face 128)."""
    big = ((96, 160), (96, 160), (96, 160))
    leaf = ((120, 125), (96, 160) if variant == 'hit' else (150, 158), (96, 160))
    nn = (D - 1) * stride + 1
    nodes = [bytes(128)] * nn
    for i in range(D):
        box = big if i < D - 1 else leaf
        q = [v for a in range(3) for v in (box[a][0], box[a][1] - 1)]
        slot = bytes(q + ([0xff, 0] if i < D - 1 else [0, 0x41]))
        nodes[i * stride] = trees.encode_node(0, (trees.EXP,) * 3, trees.ORG, 0, 15 if i == 0 else 0, 0 if i == 0 else -stride, 0x7fffffff if i == D - 1 else stride, [slot])
    return nodes


def patch(D, stride, variant):
    g = json.load(open(RAW + '/geom.json'))['chain']
    f = '%s/chain_d%d_s%d_%s.patch' % (RAW, D, stride, variant)
    nodes = chain_tree_bytes(D, stride, variant)
    assert g['root_off'] + 128 * len(nodes) <= g['size'], 'GAS too small'
    if not os.path.exists(f): open(f, 'wb').write(struct.pack('<5I', trees.MAGIC, g['root_off'], g['rec_off'], len(nodes), 1) + b''.join(nodes) + struct.pack('<II', 0, 0))
    return f


def chain_run(label, D, stride, variant, s, reps):
    t = stamp(); pf, gf = '%s/%s_%s.probe' % (RAW, label, t), '%s/%s_%s.gas' % (RAW, label, t)
    j, out = launch('chain', s, rayfile(-10., 0., 0., (1., 0., 0.)), label, ['--flush', '256', '--repeat', str(reps), '--probe', pf, '--dump-gas', gf], ['--aabb', '--gas-patch', patch(D, stride, variant)])
    d = open(gf, 'rb').read(); res, ctl = residency(pf); root = struct.unpack_from('<Q', d, 0x20)[0]; n = j['islog'][0][0]
    wo = j['warp_out'][0]
    if (n > 0) != (variant == 'hit') or (s == 1 and bool(wo[3]) != (variant == 'hit')): sys.exit('STOP %s: OptiX calls %d, unit hit word %d, variant %s' % (label, n, wo[3], variant))
    cyc = [l['per_block'][0]['warp_clk'][0] for l in j['launches']]
    rs = lambda i: res[(root + 128 * i) // 32:(root + 128 * i) // 32 + 4]
    nn = (D - 1) * stride + 1
    chain = [i * stride for i in range(D)]
    return dict(D=D, stride_nodes=stride, variant=variant, stage=s, control=ctl, cycles_med=float(np.median([e - st for st, e in cyc])), cycles=[e - st for st, e in cyc],
                chain_resident=[round(float(rs(i).min()), 2) for i in chain],
                next128=[round(float(rs(i + 1).max()), 2) for i in chain if i + 1 not in chain], prev128=[round(float(rs(i - 1).max()), 2) for i in chain if i > 0 and i - 1 not in chain],
                other_resident=[i for i in range((len(d) - root) // 128) if i not in chain and rs(i).max() > 0.5][:60], raw=out, probe=pf, gas=gf)


def small():
    pick = json.load(open(RAW + '/rays.json'))
    for k in ('R1', 'R0'):
        r = tri_run('small_tri_' + k, k, pick, 1, 1); print('small', k, 'cycles', r['cycles_med'], 'control', r['control'], flush=True)
    for v in ('miss', 'hit'):
        r = chain_run('small_chain_' + v, 4, 1, v, 1, 1); print('small chain', v, 'cycles', r['cycles_med'], 'control', r['control'], flush=True)


def tri():
    pick = json.load(open(RAW + '/rays.json')); fn = '%s/tri_%s.jsonl' % (RAW, stamp()); f = open(fn, 'x')
    for k in ('R0', 'R1', 'R2', 'R3'):
        for s in (0, 1):
            r = tri_run('tri_%s_s%d' % (k, s), k, pick, s, REPS); f.write(json.dumps(r, default=lambda v: v.item()) + "\n"); f.flush()
            print({x: r[x] for x in r if x not in ('raw', 'probe', 'gas', 'visited_node_sectors', 'expected_block_sectors')}, flush=True)
    print('raw', fn)


def chain():
    fn = '%s/chain_%s.jsonl' % (RAW, stamp()); f = open(fn, 'x')
    for ps in range(2):
        pts = [(D, st, v, s) for D in (4, 8, 12) for st in (1, 32) for v in ('miss', 'hit') for s in (0, 1)]
        for D, st, v, s in (pts if ps == 0 else pts[::-1]):
            r = chain_run('chain_d%d_x%d_%s' % (D, st, v), D, st, v, s, REPS); r['proc'] = ps; f.write(json.dumps(r, default=lambda v: v.item()) + "\n"); f.flush()
            print('D%d stride %4d B %-4s s%d: %.0f cycles, chain resident %s, +128 %s, -128 %s, other %s, control warm %.2f cold med %.0f' % (D, 128 * st, v, s, r['cycles_med'], min(r['chain_resident']), r['next128'], r['prev128'], r['other_resident'][:8], r['control']['warm_frac_l2'], r['control']['cold_med']), flush=True)
    print('raw', fn)


if __name__ == '__main__':
    dict(build=build, geom=geom, gate=gate, small=small, tri=tri, chain=chain)[sys.argv[1]]()
