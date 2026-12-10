"""LocOpt_1 task 1(a): start the traversal at a depth 2 inner node with the climb bit (predictions: model/predictions_locopt_1.md). One warp, hit and miss rays, against OptiX.
    climb_start.py dump | plan | gate | run | check      (each step alone, never piped into the next; stop at the first fault)
Own encoder kernel (build_patch --emit --clock) built in /dev/shm/locopt/t1; every stage 1 launch goes through ttu/harness/setup3/run.py. Raw: /dev/shm/locopt/t1/raw."""
import json, math, os, random, struct, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'BVH_5'))
import stagegate, gas  # noqa: E402
D = '/dev/shm/locopt/t1'; RAW = D + '/raw'; WRAP = os.path.join(ROOT, 'ttu', 'harness', 'setup3', 'run.py')
ENV = dict(os.environ, TTU_GPU='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_HOME=os.path.expanduser('~/opt/cuda-12.8'))
SCENES = ('soup:2000', 'soup:100000')
CLIMB, PLAIN = '82484000', '2484000'
RESUME = ['--gopaque', '--warps', '1', '--resume', '200']
ARMS = [('root', None, PLAIN), ('root_climb', None, CLIMB), ('rand_climb', 'rand', CLIMB), ('cont_climb', 'cont', CLIMB), ('rand_sub', 'rand', PLAIN), ('cont_sub', 'cont', PLAIN)]


def stamp(): return time.strftime('%Y%m%dT%H%M%S') + '_%d' % (time.time_ns() % 1000000)


def rays():
    g = random.Random(20261210); out = []
    for i in range(32):
        if i % 4 == 3:   # miss rays: start outside the soup box and point away
            o = (3.0, g.uniform(-1, 1), g.uniform(-1, 1)); d = (1.0, 0.0, 0.0)
        else:
            o = tuple(g.uniform(-1, 1) for _ in range(3)); d = [g.gauss(0, 1) for _ in range(3)]; l = math.sqrt(sum(x * x for x in d)); d = tuple(x / l for x in d)
        out.append((o, 0.0, d, 1e16))
    return out


def rayfile():
    f = D + '/rays32.bin'
    if not os.path.exists(f):
        with open(f, 'xb') as h: h.write(b''.join(struct.pack('<8f', *o, t0, *d, t1) for o, t0, d, t1 in rays()))
    return f


def tag(s): return s.replace(':', '')


def launch(binp, scene, label, extra):
    out = '%s/%s_%s_%s.json' % (RAW, label, tag(scene), stamp())
    p = subprocess.run([sys.executable, WRAP, binp, 'file:' + rayfile(), 'zero', out, '--scene', scene] + RESUME + extra, env=ENV, capture_output=True, text=True, timeout=120)
    if p.returncode: sys.exit('STOP %s %s: exit %d\n%s\n%s' % (label, scene, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    j = json.load(open(out))
    if j.get('ttu_status') != 'no error' or j.get('resume_status', 'no error') != 'no error': sys.exit('STOP %s %s: %s %s' % (label, scene, j.get('ttu_status'), j.get('resume_status')))
    return out, j


def dump():
    os.makedirs(RAW, exist_ok=True)
    for s in SCENES:
        launch(D + '/k_s0', s, 'dump', ['--dump-gas', '%s/gas_%s.bin' % (D, tag(s))])
        d = open('%s/gas_%s.bin' % (D, tag(s)), 'rb').read(); W = gas.walk(d)
        depth = [n['depth'] for n in W.values()]
        print(s, 'nodes', len(W), 'by depth', [depth.count(k) for k in range(max(depth) + 1)])


def entry(box, o, d, tmin):
    """slab entry distance of a ray into a box, clamped to tmin; None if missed"""
    t0, t1 = tmin, 1e30
    for a in range(3):
        lo, hi = box[a]
        if abs(d[a]) < 1e-30:
            if o[a] < lo or o[a] > hi: return None
            continue
        x, y = (lo - o[a]) / d[a], (hi - o[a]) / d[a]
        t0 = max(t0, min(x, y)); t1 = min(t1, max(x, y))
    return t0 if t0 <= t1 else None


def plan():
    R = rays(); g = random.Random(7)
    for s in SCENES:
        d = open('%s/gas_%s.bin' % (D, tag(s)), 'rb').read(); W = gas.walk(d)
        d2 = [n for n in W.values() if n['depth'] == 2]
        for kind in ('rand', 'cont'):
            lines = []; ncont = 0
            for o, _, _, _ in R:
                inside = [n for n in d2 if all(lo <= o[a] <= hi for a, (lo, hi) in enumerate(n['box']))]
                ncont += bool(inside)
                n = g.choice(inside) if kind == 'cont' and inside else g.choice(d2)
                lines.append(','.join(map(str, n['path'])))
            with open('%s/starts_%s_%s.txt' % (D, tag(s), kind), 'x') as h: h.write(''.join(x + '\n' for x in lines))
            print(s, kind, 'depth 2 nodes', len(d2), 'origins inside some depth 2 box', ncont, 'of', len(R))


def arm_args(scene, kind, flags):
    a = ['--start-path', 'root:' + flags]
    if kind: a += ['--start-file', '%s/starts_%s_%s.txt' % (D, tag(scene), kind)]
    return a


def gate():
    cases = []
    for s in SCENES:
        for kind, flags in ((None, PLAIN), ('rand', CLIMB), ('cont', CLIMB)):
            cases.append((D + '/k_s0', ['file:' + rayfile(), 'zero', '%s/s0_%s_%s_%s.json' % (RAW, tag(s), kind, stamp()), '--scene', s] + RESUME + arm_args(s, kind, flags)))
    n = stagegate.suite(D + '/k_s1', cases, WRAP, env=ENV)
    print('stage 0 passed, %d cases' % n)


def judge(j, scene, kind):
    """per ray: right or wrong against OptiX; for wrong rays, where the true hit point lies relative to the start node"""
    d = open('%s/gas_%s.bin' % (D, tag(scene)), 'rb').read(); W = gas.walk(d)
    starts = open('%s/starts_%s_%s.txt' % (D, tag(scene), kind)).read().split('\n')[:32] if kind else ['root'] * 32
    bypath = {n['path']: off for off, n in W.items()}
    f32 = lambda h: struct.unpack('<f', struct.pack('<I', int(h, 16)))[0]
    wrong = []; nhit = sum(r['hit'] for r in j['ref'])
    for i, ((o, tmin, dr, _), r) in enumerate(zip(rays(), j['ref'])):
        bt, bp = j['lane_best'][i]
        ok = (bt == '0xffffffff') if not r['hit'] else (bt != '0xffffffff' and bp == r['prim'] and abs(f32(bt) - f32(r['t'])) <= 1e-6 * max(1.0, f32(r['t'])))
        if ok: continue
        info = dict(lane=i, ours=None if bt == '0xffffffff' else (bp, f32(bt)), optix=(r['prim'], f32(r['t'])) if r['hit'] else None)
        if r['hit'] and kind:
            t = f32(r['t']); P = [o[a] + t * dr[a] for a in range(3)]
            inbox = lambda b: all(lo - 1e-5 <= P[a] <= hi + 1e-5 for a, (lo, hi) in enumerate(b))
            path = () if starts[i] == 'root' else tuple(int(x) for x in starts[i].split(','))
            info['hit_in_start_box'] = inbox(W[bypath[path]]['box'])
            before, after = 0, 0
            for lv in range(len(path)):   # siblings at every level of the start path, split by the parent's distance order
                par = bypath[path[:lv]]; ch = []
                for sl, k, c, box in gas.slots(d, par):
                    e = entry(box, o, dr, tmin)
                    ch.append((sl, e, box))
                me = [(e, sl) for sl, e, _ in ch if sl == path[lv]][0]
                for sl, e, box in ch:
                    if sl == path[lv] or e is None or not inbox(box): continue
                    if me[0] is None or (e, sl) < me: before += 1
                    else: after += 1
            info['siblings_holding_hit'] = dict(before_in_order=before, after_in_order=after)
        wrong.append(info)
    return nhit, wrong


def run():
    res = {}
    for s in SCENES:
        for name, kind, flags in ARMS:
            out, j = launch(D + '/k_s1', s, name, arm_args(s, kind, flags))
            nhit, wrong = judge(j, s, kind)
            nq = [abs(x) for x in j['lane_queries']]; unf = sum(x < 0 for x in j['lane_queries'])
            res['%s %s' % (s, name)] = dict(raw=out, optix_hits=nhit, wrong=len(wrong), unfinished=unf, sessions_max=max(nq), detail=wrong)
            print('%-12s %-11s OptiX hits %2d of 32, wrong %2d, unfinished %d, most queries %d' % (s, name, nhit, len(wrong), unf, max(nq)), flush=True)
            if name == 'root' and (wrong or unf): sys.exit('STOP: the root control is not exact')
    with open('%s/summary_%s.json' % (RAW, stamp()), 'x') as h: json.dump(res, h, indent=1)
    for k, v in res.items():
        for w in v['detail'][:3]: print(k, w)
        if v['detail']:
            h = [w for w in v['detail'] if 'siblings_holding_hit' in w]
            print(k, 'wrong with a hit %d: hit inside start box %d, in an earlier sibling box %d, only in later sibling boxes %d' % (
                len(h), sum(w['hit_in_start_box'] for w in h), sum(w['siblings_holding_hit']['before_in_order'] > 0 for w in h),
                sum(w['siblings_holding_hit']['before_in_order'] == 0 and w['siblings_holding_hit']['after_in_order'] > 0 for w in h)))


if __name__ == '__main__':
    {'dump': dump, 'plan': plan, 'gate': gate, 'run': run}[sys.argv[1]]()
