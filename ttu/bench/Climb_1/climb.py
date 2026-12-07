"""Task 1 of predictions_climb_slotorder.md: hand trees that force an exact number of waiting nodes, at one level or across levels, for the climb flag (bit 31 of
the first pending word) and the low 10 bit field of node entries. Own Trav_sem machinery (same as NodeEntry_1/fan.py).
    climb.py list | gate | run NAME... [--reps N] | analyze
Raw json: notes/tethys/climb (timestamped, never overwritten). Stage 1 only after the stage 0 gate (stagegate) for these exact trees."""
import collections, glob, importlib.util, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
import trees  # noqa: E402
sp = importlib.util.spec_from_file_location('ts', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
import resume_model as RM  # noqa: E402
RAW = os.path.expanduser('~/eoss/notes/tethys/climb')
_orig = trees.all_trees
Leaf, Node, X = trees.Leaf, trees.Node, trees.X
_x = [10]
GRID = os.environ.get('CLIMB_GRID') == '1'


def lf(w=6):
    x = _x[0]; _x[0] += 14; return Leaf(X(x, w), 0)


def one(): return Node(lf())                       # a node with one leaf: waiting node, no waiting leaf item


def relabel(root):
    order, i = [root], 0
    while i < len(order):
        order += [k for k in order[i].kids if isinstance(k, trees.Node)]; i += 1
    c = 0
    for n in order:
        for k in n.kids:
            if isinstance(k, trees.Leaf):
                k.labels = list(range(c, c + len(k.labels))); c += len(k.labels)
    return root


def W(k):
    _x[0] = 10; return relabel(Node(*[one() for _ in range(k + 1)]))


def C(k):
    """chain: one waiting node at each of k levels (first leaf deepest, nearest in +x)"""
    _x[0] = 10
    def rec(i):
        if i == k: return Node(lf())
        a = rec(i + 1); b = one(); return Node(a, b)
    return relabel(rec(0))


def D(at):
    """at = waiting nodes per level from the bottom up, e.g. (2, 2): bottom level has 2 waiting siblings, the level above 2"""
    _x[0] = 10
    def rec(i):
        if i == len(at): return Node(lf())
        a = rec(i + 1); return Node(a, *[one() for _ in range(at[::-1][i])])
    return relabel(rec(0))


def trees_():
    F = {}
    for k in (1, 2, 3, 4, 5, 8): F['W%d' % k] = W(k)
    for k in (1, 2, 3, 4, 5): F['C%d' % k] = C(k)
    F['D22'] = D((2, 2)); F['D31'] = D((3, 1)); F['D13'] = D((1, 3)); F['D211'] = D((2, 1, 1)); F['D112'] = D((1, 1, 2))
    _x[0] = 10; r = Node(one(), lf(), one(), lf(), one(), one()); F['Wl'] = relabel(r)
    _x[0] = 10; F['L5'] = relabel(Node(Node(*[lf() for _ in range(5)])))
    _x[0] = 10; F['L5n'] = relabel(Node(Node(*[lf() for _ in range(5)]), one(), one()))
    if GRID:
        for n in range(0, 6):
            for i in (0, 1, 2, 3, 4, 5, 6, 8):
                _x[0] = 10; F['G%d%d' % (n, i)] = relabel(Node(Node(*[lf() for _ in range(i + 1)]), *[one() for _ in range(n)]))   # i items inside the first node, n waiting nodes at the root
                if n and 1 + n + i <= 12:
                    _x[0] = 10; F['H%d%d' % (n, i)] = relabel(Node(one(), *[one() for _ in range(n)], *[lf() for _ in range(i)]))      # n nodes and i leaf items all at the root
    return F


def stat(t):
    nodes, recs = trees.compile_tree(t); return len(nodes), len(recs)


def stamp(name, i): return '%s/s1_none_%s_%s_r%d.json' % (RAW, name, time.strftime('%Y%m%dT%H%M%S'), i)


def snapshots(t, ray):
    """exact walk (depth first, distance order): after every leaf slot, (labels returned so far, waiting nodes, waiting leaf items, levels of waiting nodes)"""
    snaps = []; st = [('n', t, 0)]; got = 0
    while st:
        k, v, d = st.pop()
        if k == 'l':
            got += len(v.labels)
            snaps.append((got, sum(1 for kk, _, _ in st if kk == 'n'), sum(1 for kk, _, _ in st if kk == 'l'), len({dd for kk, _, dd in st if kk == 'n'}))); continue
        for _, c in reversed(RM.kids_in_order(v, ray)): st.append(('n', c, d + 1) if isinstance(c, trees.Node) else ('l', c, d + 1))
    return snaps


def analyze(F, files):
    R = trees.rays(); first_tab = collections.defaultdict(collections.Counter); tab = collections.defaultdict(collections.Counter); low = collections.defaultdict(collections.Counter); pernode = collections.Counter()
    for jf in files:
        name = os.path.basename(jf).split('_')[2]; t = F[name]; j = json.load(open(jf)); lo10 = set()
        for lane, w in enumerate(j['cands'][0]['lanes']):
            A = [w[i:i + 13] for i in range(0, len(w), 13)]; snaps = snapshots(t, R[lane]); got = 0
            for ai, a in enumerate(A):
                if a[0]: got += a[2] & 63
                words = [(a[k], a[k + 1]) for k in (5, 7, 9, 11)]
                for lo, hi in words:
                    if (hi >> 16) & 0xff == 0x48: lo10.add(hi & 0x3ff)
                first = next((hi for lo, hi in words if lo or hi), None)
                if first is None:
                    nwait = 0; s = [x for x in snaps if x[0] == got]
                    tab[name][('none', 0, 0, 0, -1)] += 1; continue
                s = [x for x in snaps if x[0] == got]
                if not s: continue
                _, wn, wl, lv = s[0]
                tab[name][(wn, wl, lv, (first >> 25) & 3, first >> 31)] += 1
                if ai == 0: first_tab[name][(wn, wl, first >> 31)] += 1
        low[name] = lo10
    analyze.first = first_tab
    return tab, low


if __name__ == '__main__':
    F = trees_(); trees.all_trees = lambda: {**_orig(), **F}
    cmd = sys.argv[1]
    if cmd == 'list':
        for k, t in F.items():
            nn, nr = stat(t); print('%-5s nodes %d records %d' % (k, nn, nr)); assert nn <= 67 and nr <= 250
    elif cmd == 'gate':
        sys.path.insert(0, os.path.join(HERE, '..', '..', 'config')); import stagegate
        os.makedirs(RAW, exist_ok=True)
        names = ['n01', 'n04', 'depth2', 'depth3', 'wide3'] + list(F)
        cases = [(T.TOP + '/none/setup3_s0', ['file:' + T.TOP + '/rays.bin', 'zero', '%s/g0_%s_%s.json' % (RAW, n, time.strftime('%Y%m%dT%H%M%S') + '_%d' % (time.time_ns() % 10**6)), '--scene', T.SCENE, '--aabb', '--warps', '1', '--gas-patch', T.patch(n)]) for n in names]
        print('stage 0 passed', stagegate.suite(T.TOP + '/none/setup3_s1', cases, os.path.join(T.S3, 'run.py'), env=T.ENV), 'cases')
    elif cmd == 'run':
        os.makedirs(RAW, exist_ok=True); reps = 1; args = sys.argv[2:]
        if '--reps' in args: i = args.index('--reps'); reps = int(args[i + 1]); args = args[:i] + args[i + 2:]
        for name in args:
            for r in range(reps):
                o = stamp(name, r)
                j = T.run('%s/none/setup3_s1' % T.TOP, o, ['--gas-patch', T.patch(name), '--dump-gas', o[:-5] + '.gas', '--resume', '60', '--cands', '1'])
                trees.check_wellformed(open(o[:-5] + '.gas', 'rb').read(), F[name])
                c = j['cands']; fin = all(bool(x['finished']) for x in c)
                print('%-5s r%d status %s, traversals %d, finished %s' % (name, r, j['cands_status'], len(c), fin), flush=True)
                if j['cands_status'] != 'no error' or not fin: sys.exit('STOP')
    elif cmd == 'analyze':
        files = sorted(glob.glob(RAW + '/s1_none_*.json'))
        if GRID: files = [f for f in files if os.path.basename(f).split('_')[2][0] in 'GH' and os.path.basename(f).split('_')[2][1:].isdigit()]
        tab, low = analyze(F, files)
        if GRID:
            for pre in 'GH':
                print('first answer, share of answers with the climb flag set; rows = waiting nodes n, cols = waiting leaf items i (%s: %s)' % (pre, 'items inside the first node' if pre == 'G' else 'items at the root with the nodes'))
                for n in range(0, 6):
                    row = []
                    for i in (0, 1, 2, 3, 4, 5, 6, 8):
                        nm = '%s%d%d' % (pre, n, i); c = collections.Counter()
                        for k, v in analyze.first.get(nm, {}).items():
                            if k[0] == n and k[1] == i: c[k[2]] += v
                        row.append('%d/%d' % (c[1], c[0] + c[1]) if c else '  -  ')
                    print('  n=%d  ' % n + '  '.join('%-6s' % r for r in row))
            sys.exit()
        for name in F:
            if name not in tab: continue
            print(name, 'low10 values:', sorted(low[name]))
            print('   (waiting nodes, waiting leaf items, levels of waiting nodes, entries, climb) : answers')
            for k, v in sorted(tab[name].items(), key=str): print('   ', k, v)
