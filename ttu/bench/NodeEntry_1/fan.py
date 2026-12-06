"""Part B of predictions_nodeentry.md: hand built trees with OptiX's fan out (up to 12 slots per node, empty slots, node and leaf children mixed, 3 to 5 levels),
leaf boxes scattered along x so the distance order differs from the slot order at every level. Own Trav_sem machinery (own encoder build, custom primitive GAS patch).
    fan.py list                    trees, CPU only (well formed, node count, levels)
    fan.py gate                    stage 0 gate (trav_gate cases) of the Trav_sem build
    fan.py run NAME...             stage 1, one warp, 32 single rays per tree, --cands 1 (stops at the first failure); raw json to notes/tethys/nodeentry/fan
    fan.py decode [NAME...]        CPU: the answers' words against the exact walk, three readings of the cursor
"""
import glob, importlib.util, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
import trees  # noqa: E402
sp = importlib.util.spec_from_file_location('ts', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
import resume_model as RM  # noqa: E402
RAW = os.path.expanduser('~/eoss/notes/tethys/nodeentry/fan')
_orig = trees.all_trees


def rnd_tree(seed, fans, pnode=0.5, pempty=0.15, w=(1, 2)):
    """fans[d] = max slots at depth d. Slots: empty (pempty), internal node (pnode, unless last level), else leaf. Leaves get distinct x cells."""
    rng = np.random.default_rng(seed)
    cells = list(rng.permutation(np.arange(3, 252, 2)))   # leaf x positions, scattered
    nid = [0]

    def build(d):
        n = int(rng.integers(max(2, fans[d] // 2), fans[d] + 1)); kids = []
        for s in range(n):
            u = rng.random()
            if u < pempty and s not in (0, n - 1):
                kids.append(None)
            elif d + 1 < len(fans) and u < pempty + pnode:
                kids.append(build(d + 1))
            else:
                if not cells:
                    continue
                x = int(cells.pop()); kids.append(trees.Leaf(trees.X(x, int(rng.integers(w[0], w[1] + 1)), y=(100 + int(rng.integers(0, 20)), 150), z=(100, 150 + int(rng.integers(0, 10)))), nid[0])); nid[0] += 1
        if not [k for k in kids if k is not None]:
            kids = [trees.Leaf(trees.X(int(cells.pop()), 2), nid[0])]; nid[0] += 1
        return trees.Node(*kids)
    root = build(0)
    # labels must be 0..n-1 in RECORD order (compile_tree assigns records in slot order per node, BFS); relabel by compile order
    return root


def relabel(root):
    """labels in record order of compile_tree (BFS over nodes, slot order)."""
    order, i = [root], 0
    while i < len(order):
        order += [k for k in order[i].kids if isinstance(k, trees.Node)]; i += 1
    c = 0
    for n in order:
        for k in n.kids:
            if isinstance(k, trees.Leaf):
                k.labels = list(range(c, c + len(k.labels))); c += len(k.labels)
    return root


def pick(seed0, fans, pnode, pempty, levels, lo=25, hi=64):
    for seed in range(seed0, seed0 + 500):
        try:
            t = relabel(rnd_tree(seed, fans, pnode, pempty))
            nn, nr, lv = stat(t)
        except (IndexError, AssertionError):
            continue
        if lv == levels and lo <= nn <= hi and nr <= 250:
            return t
    raise SystemExit('no tree for %r' % (fans,))


def fan_trees():
    F = {}
    F['f12a'] = pick(100, [12, 6, 4], 0.55, 0.15, 3)            # 3 levels of nodes
    F['f12b'] = pick(200, [12, 5, 4, 3], 0.55, 0.15, 4)          # 4 levels
    F['f12c'] = pick(300, [12, 4, 4, 3, 3], 0.6, 0.15, 5)        # 5 levels
    F['f12d'] = pick(400, [12, 12, 3], 0.45, 0.25, 3)            # wide, many empty slots
    F['f12e'] = pick(500, [10, 6, 5, 4], 0.6, 0.1, 4)
    F['f12f'] = pick(600, [12, 3, 3, 3, 3], 0.7, 0.05, 5)        # deep, narrow below the root
    return F


def stat(t):
    nodes, recs = trees.compile_tree(t)
    def lv(n): return 1 + max([lv(k) for k in n.kids if isinstance(k, trees.Node)] or [0])
    mx = max(len(n.kids) for n in [t] + [k for k in sum(([k] for n in [t] for k in n.kids), []) if isinstance(k, trees.Node)])
    return len(nodes), len(recs), lv(t)


def stamp(name): return '%s/s1_none_%s_%s.json' % (RAW, name, time.strftime('%Y%m%dT%H%M%S'))


if __name__ == '__main__':
    F = fan_trees(); trees.all_trees = lambda: {**_orig(), **F}
    cmd = sys.argv[1]
    if cmd == 'list':
        for k, t in F.items():
            nn, nr, lv = stat(t); print(k, 'nodes', nn, 'records', nr, 'levels (nodes)', lv, 'max slots', max(len(n.kids) for n in [t]))
            assert nn <= 67 and nr <= 256
    elif cmd == 'gate':
        sys.path.insert(0, os.path.join(HERE, '..', '..', 'config')); import stagegate
        os.makedirs(RAW, exist_ok=True)
        cases = [(T.TOP + '/none/setup3_s0', ['file:' + T.TOP + '/rays.bin', 'zero', '%s/g0_%s_%s.json' % (RAW, n, time.strftime('%Y%m%dT%H%M%S') + '_%d' % (time.time_ns() % 10**6)), '--scene', T.SCENE, '--aabb', '--warps', '1', '--gas-patch', T.patch(n)])
                 for n in ['n01', 'n04', 'depth2', 'depth3', 'wide3', 'f12a', 'f12c']]
        print('stage 0 passed', stagegate.suite(T.TOP + '/none/setup3_s1', cases, os.path.join(T.S3, 'run.py'), env=T.ENV), 'cases')
    elif cmd == 'run':
        os.makedirs(RAW, exist_ok=True)
        for name in sys.argv[2:]:
            o = stamp(name)
            j = T.run('%s/none/setup3_s1' % T.TOP, o, ['--gas-patch', T.patch(name), '--dump-gas', o[:-5] + '.gas', '--resume', '60', '--cands', '1'])
            trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), F[name])
            c = j['cands']; fin = all(bool(r['finished']) for r in c)
            print('%-6s status %s, traversals %d, finished %s, sessions %d' % (name, j['cands_status'], len(c), fin, sum(len(w) // 13 for w in c[0]['lanes'])), flush=True)
            if j['cands_status'] != 'no error' or not fin: sys.exit('STOP')
