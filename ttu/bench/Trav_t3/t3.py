"""Parent pointer test (T0, T1) and zero length rays (predictions: model/predictions_trav_t3.md).
Own checked --emit --clock --smfilter build; custom primitive trees written by setup3 --gas-patch-late (OptiX never traverses them); GPU 1.

    t3.py build                       host, PTX, stage 0 / 1, ray files under /dev/shm/t3 (no GPU run)
    t3.py geom RAW
    t3.py stage0 RAW CASE...          no TTU instruction; GAS read back and byte checked
    t3.py stage1 RAW LANES REPS CASE...
    t3.py predict-t1 RAW OUT.json     CPU: predicted T1 sequences from the words of the unedited control runs
CASE = z_<tree> (zero length) | t0_<tree>_n<node>_b<0|1> (fresh start at that node, bit 31 of the start word off / on) | t1c_<tree> (control) | t1_<tree>_n<node>s<slot>."""
import glob, json, math, os, re, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SEM = os.path.join(HERE, '..', 'Trav_sem')
sys.path.insert(0, SEM)
import trees, mal, resume_model as M  # noqa: E402
sys.path.insert(0, SEM)
import run as T2  # noqa: E402
from trees import Leaf, Node, X, W_  # noqa: E402
import numpy as np  # noqa: E402

TOP = '/dev/shm/t3'
FLAGS0, FLAGS1 = '2484000', '82484000'


def cube(r, label):
    return Leaf(((128 - r, 128 + r),) * 3, label)


def zero_trees():
    T = {}
    radii = [40, 12, 70, 25, 100, 8, 55, 18, 85, 33, 62, 47]
    T['z_nest'] = Node(*[cube(r, i) for i, r in enumerate(radii)])
    T['z_two'] = Node(Node(cube(30, 0), cube(90, 1), cube(10, 2)), cube(70, 3), Node(cube(50, 4), cube(110, 5), cube(20, 6)), cube(5, 7))
    T['z_depth'] = Node(Node(Node(cube(20, 0), cube(60, 1)), Node(cube(100, 2), cube(14, 3))), Node(Node(cube(80, 4), cube(26, 5)), Node(cube(44, 6), cube(114, 7))))
    off = lambda x0, l: Leaf(((x0, x0 + 20), (96, 160), (96, 160)), l)   # boxes away from the centre
    T['z_part'] = Node(off(200, 0), cube(60, 1), off(20, 2), Node(off(180, 3), cube(30, 4)), cube(90, 5), off(60, 6))
    return T


def zero_rays():
    R = []
    add = lambda o, d, tmin, tmax: R.append((tuple(o), tmin, tuple(np.array(d, float) / np.linalg.norm(d)), tmax))
    O = [(0.01, 0.02, 0.03), (-0.2, 0.1, -0.05), (0.3, -0.25, 0.15), (-0.1, -0.1, 0.2)]
    D = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0.5, -0.7, 0.4)]
    for i in range(8):
        add(O[i % 4], D[(i // 2) % 4], 0.0, 0.0)
    for i in range(12):
        add(O[i % 4], D[(i // 4) % 4], 0.0, 1e-16)
    for i in range(6):                       # a point at distance 2 along the ray: tmin = tmax = 2
        add(O[i % 4], D[i % 4], 2.0, 2.0)
    for i in range(6):                       # control: long ray from inside
        add(O[i % 4], D[i % 4], 0.0, 1e16)
    return R


def par_trees():
    xs = [8 + 14 * i for i in range(16)]
    return {'depth4': trees.interleave(4, 2, xs), 'wide4': wide4()}


def wide4():
    """Root with 4 children (weight 1), each a binary tree of depth 3: for +x rays slot order is visit order at every node."""
    lab = [0]

    def rec(level, index):
        if level == 4:
            l = lab[0]; lab[0] += 1
            return Leaf(X(8 + 7 * index, 3), l)
        fan, w = (4, 1) if level == 0 else (2, (4, 8, 16)[level - 1])
        return Node(*[rec(level + 1, index + c * w) for c in range(fan)])
    return rec(0, 0)


def xrays(both):
    R = []
    for i in range(32):
        y, z = -1.5 + 0.4 * (i % 8), -1.2 + 0.7 * ((i // 8) % 4)
        s = -1 if both and i >= 16 else 1
        R.append(((-10.0 * s, y, z), 0.0, (float(s), 0.0, 0.0), 1e16))
    return R


def case(name):
    """-> dict(tree, rays, rays name, start node or None, flags, slot override)"""
    if name.startswith('z_'):
        return dict(tree=zero_trees()[name], R=zero_rays(), rn='zero', node=None, bit=0, ov=None)
    m = re.fullmatch(r't0_(\w+?)_n(\d+)_b([01])', name)
    if m:
        return dict(tree=par_trees()[m[1]], R=xrays(True), rn='both', node=int(m[2]), bit=int(m[3]), ov=None)
    m = re.fullmatch(r't1c_(\w+)', name)
    if m:
        return dict(tree=par_trees()[m[1]], R=xrays(False), rn='plus', node=None, bit=0, ov=None)
    m = re.fullmatch(r't1_(\w+?)_n(\d+)s(\d+)', name)
    t = par_trees()[m[1]]
    node, slot = int(m[2]), int(m[3])
    order, par, true = M.index(t)
    # safety: the new slot must be a used child of the parent that is LATER than the true one in visit order for every ray used
    for r in xrays(False):
        k = [s for s, _ in M.kids_in_order(order[par[node]], r)]
        assert slot in k and k.index(slot) > k.index(true[node]), 'refused: slot %d is not later than %d in visit order' % (slot, true[node])
    return dict(tree=t, R=xrays(False), rn='plus', node=None, bit=0, ov={node: slot})


def t0_pred(c, ray, bit):
    order, par, slot = M.index(c['tree'])
    n = c['node']
    out = M.expand(order[n], ray)
    while bit and par[n] is not None:
        out += M.expand(order[par[n]], ray, slot[n]); n = par[n]
    return out


def predict(c, i):
    if c['node'] is not None:
        return t0_pred(c, c['R'][i], c['bit'])
    return trees.predict(c['tree'], c['R'][i])


def check_t0_safety(c):
    order, par, slot = M.index(c['tree'])
    for r in c['R']:
        n = c['node']
        assert M.expand(order[n], r), 'refused: a ray has no candidate in the start subtree'
        while par[n] is not None:
            assert slot[n] in [s for s, _ in M.kids_in_order(order[par[n]], r)], 'refused: a ray misses an ancestor slot of the start node'
            n = par[n]


def build():
    mal.TOP = TOP
    mal.build()
    for name, R in (('zero', zero_rays()), ('both', xrays(True)), ('plus', xrays(False))):
        open('%s/rays_%s.bin' % (TOP, name), 'wb').write(b''.join(struct.pack('<8f', *o, tmin, *d, tmax) for o, tmin, d, tmax in R))


def args(name, c):
    g = json.load(open(TOP + '/geom.json'))
    f = '%s/%s.patch' % (TOP, name)
    open(f, 'wb').write(trees.patch_file(c['tree'], g['root_off'], g['rec_off'], c['ov']))
    extra = ['--gas-patch-late', f]
    if c['node'] is not None:
        check_t0_safety(c)
        extra += ['--start', '%x:%s' % (g['root_off'] + 128 * c['node'], FLAGS1 if c['bit'] else FLAGS0)]
    return extra


def stage0(raw, names):
    for name in names:
        c = case(name)
        o = T2.stamp(raw, 's0_' + name)
        mal.go(TOP + '/setup3_s0', c['rn'], o, args(name, c) + ['--dump-gas', o[:-5] + '.gas'])
        trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), c['tree'], slot_override=c['ov'])
        print('%-22s stage 0 ok' % name, flush=True)


def stage1(raw, lanes, reps, names):
    for name in names:
        c = case(name)
        o = T2.stamp(raw, 's1_%d_%s' % (lanes, name))
        extra = args(name, c) + ['--dump-gas', o[:-5] + '.gas', '--resume', '45', '--cands', str(reps)]
        if lanes == 1:
            extra += ['--active', '1', '--idle', 'mask']
        j = mal.go(TOP + '/setup3_s1', c['rn'], o, extra)
        trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), c['tree'], slot_override=c['ov'])
        runs = j['cands']
        S = mal.sequences(j, c['tree'], lanes)
        if j['cands_status'] != 'no error' or not all(r['finished'] == 32 for r in runs) or S is None or (c['node'] is not None and j['start_flags'].lower() != '0x' + (FLAGS1 if c['bit'] else FLAGS0)):
            sys.exit('STOP: %s status %s finished %s pointers %s' % (name, j['cands_status'], [r['finished'] for r in runs][:3], 'bad' if S is None else 'ok'))
        line = '%-22s %2d lane(s) x %3d: no error, finished, identical %s' % (name, lanes, reps, all(r['lanes'] == runs[0]['lanes'] for r in runs))
        if not name.startswith('t1_'):
            line += ', = prediction %d / %d' % (sum(S[i] == predict(c, i) for i in range(lanes)), lanes)
        else:
            line += ', = unedited sequence %d / %d, candidates %s' % (sum(S[i] == trees.predict(c['tree'], c['R'][i]) for i in range(lanes)), lanes, sorted(set(map(len, S))))
        print(line, flush=True)


def predict_t1(raw, outf):
    """For every lane: walk the control run's answers; at the first answer whose remaining list changes when the stored slot is replaced, predict
    candidates so far + the list decoded with the replaced slot. Otherwise the sequence is unchanged."""
    out = {}
    for name in ('t1_wide4_n1s2', 't1_wide4_n1s3', 't1_depth4_n1s1', 't1_depth4_n3s1'):
        c = case(name)
        tname = name.split('_')[1]
        j = json.load(open(sorted(glob.glob('%s/s1_32_t1c_%s_2*.json' % (raw, tname)))[-1]))
        g, root_off = int(j['gas'], 16) & 0xffffffff, int(j['root_off'], 16)
        t = c['tree']
        recs = trees.compile_tree(t)[1]
        idx = M.index(t)
        order, par, slot = idx
        node, new = list(c['ov'].items())[0]
        edited = (order, par, [new if k == node else s for k, s in enumerate(slot)])
        seqs, changed = [], 0
        for lane, w in enumerate(j['cands'][0]['lanes']):
            got, pred = [], None
            for i in range(0, len(w), 13):
                a = w[i:i + 13]
                if a[0]:
                    off = ((((a[4] << 32) | a[3]) * 8) - int(j['gas'], 16) - 384) // 8
                    got += recs[off: off + (a[2] & 63)]
                words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]
                climb = next((hi for lo, hi in words if lo or hi), 0) >> 31 == 1
                x = M.decode(words, c['R'][lane], idx, recs, g, root_off, climb)[0]
                y = M.decode(words, c['R'][lane], edited, recs, g, root_off, climb)[0]
                if x != y:
                    pred = got + y
                    break
            changed += pred is not None
            seqs.append(pred if pred is not None else trees.predict(t, c['R'][lane]))
        out[name] = seqs
        print('%-16s lanes whose sequence should change: %d / 32; predicted lengths %s; lane 0: %s' % (name, changed, sorted(set(map(len, seqs))), seqs[0]))
    open(outf, 'x').write(json.dumps(out, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    cmd = sys.argv[1]
    mal.TOP = TOP
    if cmd == 'build':
        build()
    else:
        raw = sys.argv[2]; os.makedirs(raw, exist_ok=True)
        if cmd == 'geom':
            g = T2.stamp(raw, 'geom')
            mal.go(TOP + '/setup3_s0', 'plain', g, ['--no-ttu', '--dump-gas', g[:-5] + '.gas'])
            d = open(g[:-5] + '.gas', 'rb').read()
            j = dict(root_off=struct.unpack_from('<Q', d, 0x20)[0], rec_off=struct.unpack_from('<I', d, 0xa0)[0], size=len(d))
            json.dump(j, open(TOP + '/geom.json', 'w')); print(j)
        elif cmd == 'stage0':
            stage0(raw, sys.argv[3:])
        elif cmd == 'stage1':
            stage1(raw, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
        else:
            predict_t1(raw, sys.argv[3])
