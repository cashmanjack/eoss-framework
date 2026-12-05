"""TPC pairs with the light loop kernel, and saturated costs (predictions: model/tpcfast/predictions.md). The persistent loop kernel (OptiX group copy, check_seq), 20 warps per SM,
G = 65 blocks of which only the blocks on the chosen SMs run. Builds: old = F641's (56 B stored per ray, a new record per ray); new = --coal --hoist --lean-ld (one 16 B record per ray),
a new record per ray; same = the same, every round reuses the lane's record. Stage gate: stage 1 runs only after stagegate.suite has run every stage 0 case of that build.
Every ray of every running block is compared with OptiX. RTX 4090, GPU 1.

    run.py build | pool | gate | first | go | cost | report FILE... | costreport FILE        (stop at the first fault, hang or wrong result)"""
import importlib.util, json, os, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import common as C  # noqa: E402
import stagegate  # noqa: E402


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


S1 = load('sus1', os.path.join(HERE, '..', 'Sus_1', 'run.py'))
S2 = load('sus2', os.path.join(HERE, '..', 'Sus_2', 'run.py'))
T = load('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py'))
TOP = '/dev/shm/tpcfast'; RAW = os.path.expanduser('~/eoss/notes/tethys/tpcfast'); WRAP = os.path.join(C.S3, 'run.py')
G, W, K = 65, 20, 32
L = 32 * W
BLOCK_OF_SM = {0: 0, 1: 64, 2: 1}
FILL = 0x77777777
# kind: (rounds, new record per ray, build flags, host flags, registers)
KIND = {'old': (64, True, [], [], 72), 'new': (128, True, ['--coal', '--hoist', '--lean-ld'], ['--coal'], 96),
        'same': (256, False, ['--coal', '--hoist', '--lean-ld'], ['--coal'], 96)}
LAYERS = 'tris:%s/layers64.bin' % TOP
# case: (scene, ray set, opaque, expected hit fraction)
CASE = {'miss4': ('par:4:s', 'par', False, 0.0), 'miss16': ('par:16:s', 'par', False, 0.0), 'miss64': ('par:64:s', 'par', False, 0.0), 'miss256': ('par:256:s', 'par', False, 0.0),
        'hit_soup': ('soup:200000', 's0', True, 1.0), 'hit_layers': (LAYERS, 'last', True, 1.0),
        'rand0.1': ('soup:200000', 's0.1', True, None), 'rand1': ('soup:200000', 's1', True, None)}
TPC_CASES = [(k, c) for c in CASE for k in KIND if not (k == 'same' and c.startswith('rand'))]
SOUP538 = 'soup:100000:0.05'
for n in (128, 512, 1024):
    CASE['miss%d' % n] = ('par:%d:s' % n, 'par', False, 0.0)
CASE['cost_new'] = (SOUP538, 'pool_new', True, 0.0)
CASE['cost_same'] = (SOUP538, 'pool_same', True, 0.0)
COST_CASES = [('same', 'miss%d' % n) for n in (64, 128, 256, 512, 1024)] + [('same', 'cost_same'), ('new', 'cost_new')]
ALL = list(dict.fromkeys(TPC_CASES + COST_CASES))
PLACES = [('solo', '0,0'), ('sib', '0,1'), ('other', '0,2')]


def binp(kind, stage): return '%s/%s_s%d' % (TOP, kind, stage)


def rayfile(kind, rs):
    R = KIND[kind][0] if KIND[kind][1] else 1
    f = '%s/rays_%s_R%d.bin' % (TOP, rs, R)
    if os.path.exists(f): return f
    if rs.startswith('pool'):
        pool = np.load(TOP + '/pool.npy')
        base = pool[:R * L]; assert len(base) == R * L
    elif rs == 'par':
        base = np.tile(np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4'), (R * L, 1))
    elif rs == 'last':
        x, y = S2.RAYS['last']; base = np.tile(np.array([x, y, -1, 0, 0, 0, 1, 1e16], '<f4'), (R * L, 1))
    elif rs == 's0':
        base = np.tile(S1.base_rays(0.0, 1), (R * L, 1))
    else:
        base = S1.base_rays(float(rs[1:]), R * L)
    with open(f, 'xb') as out:
        for r in range(R):
            for b in range(G):   # every block the same rays, rotated by 7 warps per block (as Sus_1); block 0 gets the base order
                out.write(np.roll(base[r * L:(r + 1) * L], -32 * 7 * b, axis=0).astype('<f4').tobytes())
    return f


def build():
    os.makedirs(TOP)                                    # a new directory only
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', C.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', C.S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    z = [0.05 * k for k in range(64)]
    tri = [[-.8, -.8, h, .8, -.8, h, 0, .8, h] for h in z[:63]] + [[-.8, -.8, z[63], -.8, .8, z[63], .8, .8, z[63]]]
    np.array(tri, '<f4').tofile(TOP + '/layers64.bin')
    for kind, (R, new, flags, _, regs) in KIND.items():
        for stage in (0, 1):
            out = binp(kind, stage)
            cmd = [C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--slim', '--remap', '--compact-out', '--regs', str(regs), '--max-out', '61',
                   '--loop', str(K), '--outer', str(R), '--stride', str(G * L * 96 if new else 0), '--smfilter', '--out', out] + ([] if new else ['--same-record']) + flags
            p = subprocess.run(cmd, capture_output=True, text=True, env=C.ENV)
            if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
            c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
            print(kind, 'stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)


def host_args(kind, case, sms, repeat):
    R, new, _, host, _ = KIND[kind]
    scene, _, opaque, _ = CASE[case]
    ex = ['--scene', scene, '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(G), '--repeat', str(repeat), '--quick', '--sms', sms] + host
    if new: ex += ['--outer', str(R)]
    if opaque: ex.append('--gopaque')
    return ex


def pool():
    """Independent random rays that miss the F538 soup (OptiX decides; stage 0 build, --no-ttu), and the tree for the CPU node count."""
    C.idle()
    C3 = load('cost3', os.path.join(HERE, '..', 'Cost_3', 'run.py'))
    f, ref, gasf = TOP + '/pool_cand.bin', TOP + '/pool_ref.bin', TOP + '/pool.gas'
    pools, need, seed = [], 128 * L, 13
    while sum(map(len, pools)) < need:
        g = np.random.default_rng(seed); seed += 1
        o = g.uniform(-1, 1, (G * L, 3)); d = g.normal(size=(G * L, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
        a = np.column_stack([o, np.zeros(len(o)), d, np.full(len(o), 1e16)]).astype('<f4')
        for x in (f, ref):
            if os.path.exists(x): os.remove(x)
        a.tofile(f)
        p = subprocess.run([C.VENV, WRAP, binp('same', 0), 'file:' + f, 'zero', '%s/pool_%s.json' % (RAW, C.stamp()), '--scene', SOUP538, '--gopaque', '--warps', str(W), '--blockrays', '--slim', '--loop',
                            '--blocks', str(G), '--coal', '--no-ttu', '--dump-ref', ref, '--dump-gas', gasf, '--sms', '0,0'], capture_output=True, text=True, env=C.ENV, timeout=90)
        if p.returncode or 'exit 0' not in p.stdout: sys.exit('STOP pool\n' + p.stdout[-3000:] + p.stderr[-2000:])
        y = np.fromfile(ref, np.uint32).reshape(-1, 8)
        pools.append(a[y[:, 0] == 0])
        print('candidates', len(a), 'misses', len(pools[-1]), flush=True)
    P = np.concatenate(pools)[:need]
    np.save(TOP + '/pool.npy', P)
    for k, m in (('new', len(P)), ('same', L)):   # CPU nodes and leaf slots entered per ray, 4,000 rays (all of them for the 640 of "same")
        idx = np.arange(m) if m <= 4000 else np.random.default_rng(3).choice(m, 4000, replace=False)
        c = C3.counts(gasf, P[idx, 0:3], P[idx, 4:7])
        json.dump(dict(rays=len(idx), nodes=float(c[:, 0].mean()), slots=float(c[:, 1].mean())), open('%s/counts_%s_%s.json' % (RAW, k, C.stamp()), 'x'))
        print(k, 'nodes per ray %.2f, leaf slots %.2f' % (c[:, 0].mean(), c[:, 1].mean()))


def gate():
    for kind in KIND:
        mine = [c for k, c in ALL if k == kind]
        s0 = binp(kind, 0)
        t = time.time()
        got = stagegate.suite(binp(kind, 1), [(s0, ['file:' + rayfile(kind, CASE[c][1]), 'zero', '%s/s0_%s_%s_%s.json' % (RAW, kind, c, C.stamp())] + host_args(kind, c, '0,1', 2)) for c in mine], WRAP, env=C.ENV)
        print('stage 0 passed', kind, got, '%.0f s for %d cases' % (time.time() - t, len(mine)), flush=True)


def run(label, kind, case, sms, repeat=4):
    C.idle()
    R, new, _, _, _ = KIND[kind]
    out = '%s/%s_%s_%s_%s.json' % (RAW, label, kind, case, C.stamp())
    fin, ref = '%s/fin_%s.bin' % (TOP, C.stamp()), '%s/ref_%s.bin' % (TOP, C.stamp())
    p = subprocess.run([C.VENV, WRAP, binp(kind, 1), 'file:' + rayfile(kind, CASE[case][1]), 'zero', out] + host_args(kind, case, sms, repeat) + ['--dump-final', fin, '--dump-ref', ref],
                       capture_output=True, text=True, env=C.ENV, timeout=90)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout:
        sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out))
    a = np.fromfile(fin, np.uint32).reshape(-1, G, L, 14)
    r = np.fromfile(ref, np.uint32).reshape(-1, G, L, 8)
    os.remove(fin); os.remove(ref)
    assert a.shape[0] == r.shape[0] == (R if new else 1)
    ran = sorted({BLOCK_OF_SM[int(x)] for x in sms.split(',')})
    done = [b for b in range(G) if (a[0, b, :, 13] != FILL).any()]
    if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done, ran, out))
    x, y = a[:, ran].reshape(-1, 14), r[:, ran].reshape(-1, 8)
    h = y[:, 0] == 1
    bad = int((x[:, 13] == FILL).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad: sys.exit('STOP: %d wrong or unstored rays (%s)' % (bad, out))
    want = CASE[case][3]
    if want is not None and float(h.mean()) != want: sys.exit('STOP: hit fraction %f (%s)' % (h.mean(), out))
    ms = [l['ms'] for l in j['launches']]
    return dict(kind=kind, case=case, sms=sms, rays=len(ran) * L * R, ms=st.median(ms[1:] or ms), launch_ms=ms, hit=float(h.mean()), sessions=float((K - x[:, 13].astype(np.int64)).mean()), file=out)


def first():
    for kind, case in ALL:
        x = run('first', kind, case, '0,0', repeat=1)
        print('%-5s %-10s ok: hit %.2f sessions %.2f, %.2f ms, %.1f rays/us' % (kind, case, x['hit'], x['sessions'], x['ms'], x['rays'] / x['ms'] / 1000), flush=True)


def go():
    res, f = [], '%s/summary_%s.json' % (RAW, C.stamp())
    for rep in range(3):
        for kind, case in TPC_CASES:
            for where, sms in PLACES:
                res.append(dict(run('go_%s_r%d' % (where, rep), kind, case, sms), where=where, rep=rep))
        print('rep', rep, 'ok', flush=True)
    json.dump(res, open(f, 'x')); report([f])


def cost():
    res, f = [], '%s/cost_%s.json' % (RAW, C.stamp())
    for rep in range(3):
        for kind, case in COST_CASES:
            clk = subprocess.Popen(['nvidia-smi', '-i', '1', '--query-gpu=clocks.sm,utilization.gpu', '--format=csv,noheader,nounits', '-lms', '20'], stdout=subprocess.PIPE, text=True)
            try:
                x = run('cost_r%d' % rep, kind, case, '0,0', repeat=8)
            finally:
                clk.terminate(); o = clk.communicate(timeout=10)[0]
            busy = [int(l.split(',')[0]) for l in o.split('\n') if l.strip() and int(l.split(',')[1]) > 0]
            res.append(dict(x, rep=rep, clock=st.median(busy) if busy else None, clocks=busy))
        print('rep', rep, 'ok', flush=True)
    json.dump(res, open(f, 'x')); costreport(f)


def report(files):
    res = [x for f in files for x in json.load(open(f))]
    print('%-10s %-5s %5s %6s %10s %18s %18s %9s' % ('case', 'kind', 'hit', 'sess', 'one SM/us', 'sibling', 'two TPCs', 'solo ms'))
    for case in CASE:
        for kind in KIND:
            rr = [x for x in res if x['kind'] == kind and x['case'] == case]
            if not rr: continue
            rate = lambda w: [x['rays'] / x['ms'] / 1000 for x in rr if x['where'] == w]
            base = st.median(rate('solo'))
            f = lambda w: '%.2f (%.2f to %.2f)' % (st.median(rate(w)) / base, min(rate(w)) / base, max(rate(w)) / base)
            print('%-10s %-5s %5.2f %6.2f %10.1f %18s %18s %9.2f' % (case, kind, rr[0]['hit'], rr[0]['sessions'], base, f('sib'), f('other'), st.median([x['ms'] for x in rr if x['where'] == 'solo'])))


def costreport(f):
    res = json.load(open(f))
    clocks = [c for x in res for c in x['clocks']]
    ck = st.median(clocks)
    print('SM clock while busy (nvidia-smi, 20 ms samples): median %d MHz, range %d to %d, %d samples' % (ck, min(clocks), max(clocks), len(clocks)))
    for kind, case in COST_CASES:
        v = [x['rays'] / x['ms'] / 1000 for x in res if x['kind'] == kind and x['case'] == case]
        print('%-5s %-10s %8.2f rays/us (%.2f to %.2f)  %8.2f cycles per ray per SM' % (kind, case, st.median(v), min(v), max(v), ck / st.median(v)))
    cyc = {case: ck / st.median([x['rays'] / x['ms'] / 1000 for x in res if x['case'] == case and x['kind'] == 'same']) for case in ('miss64', 'miss128', 'miss256', 'miss512', 'miss1024')}
    for lo in (64, 128):
        N = [n for n in (64, 128, 256, 512, 1024) if n >= lo]
        k, q = np.polyfit(N, [cyc['miss%d' % n] for n in N], 1)
        print('triangle slope, N %d to 1024: %.3f cycles per triangle, intercept %.1f' % (lo, k, q))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'report': report(sys.argv[2:])
    elif cmd == 'costreport': costreport(sys.argv[2])
    else: dict(build=build, pool=pool, gate=gate, first=first, go=go, cost=cost)[cmd]()
