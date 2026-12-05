"""What limits one SM on short queries (predictions: model/shortq/predictions.md). The Sus_1 / Sus_2 persistent loop kernel (build_patch --slim --remap --loop --outer,
the OptiX group copy, check_seq), ONE block of W warps. Builds differ in warps, rays per lane and what the kernel itself loads and stores; the traversal group is the same.
Stage gate: stage 1 runs only after stagegate.suite has run every stage 0 case of that build. Every ray record is compared with OptiX. RTX 4090, GPU 1.

    run.py build | gate | first | go | ncu | report FILE...        (stop at the first fault, hang or wrong result)"""
import csv, importlib.util, io, json, os, shutil, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import common as C  # noqa: E402
import stagegate  # noqa: E402
sp = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
TOP = '/dev/shm/shortq'; RAW = os.path.expanduser('~/eoss/notes/tethys/shortq'); WRAP = os.path.join(C.S3, 'run.py'); K = 32
# kind: (build flags, same record, host flags, has SM filter)
KIND = {'base': ([], False, [], True),                    # F641's kernel: 14 stored words, a new record per ray
        'same': ([], True, [], True),                     # the same, every ray reuses the lane's record
        'st4': (['--lean-st'], True, ['--lean'], True),   # 4 stored words
        'lean': (['--lean'], True, ['--lean'], True),     # 4 stored words, L1 allocating ray loads
        'coal': (['--coal'], True, ['--coal'], False)}    # one coalesced 16 byte record per ray
ROUNDS = {1: 1024, 2: 1024, 4: 1024, 8: 512, 13: 256, 20: 256, 28: 256}
SCENES = ['par:1:s', 'par:4:s', 'par:8:s', 'par:16:s', 'tri1']
RAY = np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4')


if os.environ.get('SHORTQ_MORE'):      # second step: --coal with fewer loads (predictions Q9, Q10)
    TOP = '/dev/shm/shortq_more'
    KIND = {'coal': (['--coal'], True, ['--coal'], False), 'cld': (['--coal', '--lean-ld'], True, ['--coal'], False),
            'ch': (['--coal', '--hoist'], True, ['--coal'], False), 'chld': (['--coal', '--hoist', '--lean-ld'], True, ['--coal'], False)}


def cases():
    """(kind, warps, rays per lane, scene, active lanes)"""
    if os.environ.get('SHORTQ_MORE'):
        return [(k, w, 1024, s, 32) for k in KIND for w in (13, 20) for s in ('par:16:s', 'tri1')]
    c = [('base', 20, 64, 'par:16:s', 32), ('base', 20, 64, 'tri1', 32)]                       # F641's setting
    c += [(k, 20, 256, s, 32) for k in ('base', 'same', 'coal') for s in SCENES]               # query length and hit
    c += [(k, w, ROUNDS[w], 'par:16:s', 32) for k in ('same', 'lean', 'coal') for w in ROUNDS]  # warps
    c += [('st4', 20, 256, 'par:16:s', 32), ('st4', 20, 256, 'tri1', 32), ('lean', 20, 256, 'tri1', 32)]
    c += [(k, 20, 256, 'par:16:s', a) for k in ('same', 'lean') for a in (8, 16)]              # active lanes
    c += [(k, 20, r, 'par:16:s', 32) for k in ('same', 'coal') for r in (64, 1024)]            # rays per lane
    c += [('coal', w, ROUNDS[w], 'tri1', 32) for w in ROUNDS]
    return list(dict.fromkeys(c))


def bname(kind, w, r): return '%s_w%d_r%d' % (kind, w, r)


def binp(kind, w, r, stage): return '%s/%s_s%d' % (TOP, bname(kind, w, r), stage)


def builds(): return list(dict.fromkeys((k, w, r) for k, w, r, _, _ in cases()))


def build():
    os.makedirs(TOP)                                    # a new directory only
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', C.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', C.S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    open(TOP + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    np.tile(RAY, (1024 * 28 * 32, 1)).tofile(TOP + '/rays_all.bin')
    for kind, w, r in builds():
        flags, same, _, filt = KIND[kind]
        for stage in (0, 1):
            out = binp(kind, w, r, stage)
            cmd = [C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--slim', '--remap', '--compact-out', '--regs', '72', '--max-out', '61',
                   '--loop', str(K), '--outer', str(r), '--stride', '0' if same else str(32 * w * 96), '--out', out] + (['--same-record'] if same else []) + (['--smfilter'] if filt else []) + flags
            if '--hoist' in flags: cmd[cmd.index('--regs') + 1] = '96'
            p = subprocess.run(cmd, capture_output=True, text=True, env=C.ENV)
            if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
            c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
            if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print(bname(kind, w, r), 'check_seq ALL PASS (stage 0 and 1)', flush=True)


def rays(w, r, same):
    f = '%s/rays_%d.bin' % (TOP, 32 * w * (1 if same else r))
    if not os.path.exists(f):
        np.tile(RAY, (32 * w * (1 if same else r), 1)).tofile(f)
    return f


def args(case, dump, repeat):
    kind, w, r, scene, active = case
    _, same, host, filt = KIND[kind]
    ex = ['--scene', scene, '--warps', str(w), '--blockrays', '--slim', '--loop', '--blocks', '1', '--repeat', str(repeat), '--quick'] + host
    if not same: ex += ['--outer', str(r)]
    if filt: ex += ['--sms', '0,0']
    if active != 32: ex += ['--active', str(active), '--idle', 'mask']
    if scene == 'tri1': ex.append('--gopaque')
    if dump: ex += ['--dump-final', dump[0], '--dump-ref', dump[1]]
    return ex


def tag(case): return '%s_w%d_r%d_%s_a%d' % (case[0], case[1], case[2], case[3].replace(':', ''), case[4])


def gate():
    for kind, w, r in builds():
        mine = [c for c in cases() if c[:3] == (kind, w, r)]
        s0 = binp(kind, w, r, 0)
        got = stagegate.suite(binp(kind, w, r, 1), [(s0, ['file:' + rays(w, r, KIND[kind][1]), 'zero', '%s/s0_%s_%s.json' % (RAW, tag(c), C.stamp())] + args(c, None, 2)) for c in mine], WRAP, env=C.ENV)
        print('stage 0 passed', bname(kind, w, r), got, flush=True)


def run(case, label, repeat=5, ncu=None):
    C.idle()
    kind, w, r, scene, active = case
    same = KIND[kind][1]
    out = '%s/%s_%s_%s.json' % (RAW, label, tag(case), C.stamp())
    fin, ref = '%s/fin_%s.bin' % (TOP, C.stamp()), '%s/ref_%s.bin' % (TOP, C.stamp())
    extra = args(case, (fin, ref), repeat)
    env = C.ENV
    if ncu:
        os.makedirs(TOP + '/tmp', exist_ok=True)
        env = dict(C.ENV, TMPDIR=TOP + '/tmp'); extra += ['--ncu', ncu, '--ncu-out', out[:-5] + '.csv', '--ncu-skip', '1']
    p = subprocess.run([C.VENV, WRAP, binp(kind, w, r, 1), 'file:' + rays(w, r, same), 'zero', out] + extra, capture_output=True, text=True, env=env, timeout=90)
    if p.returncode or 'exit 0' not in p.stdout or (not ncu and 'no error' not in p.stdout):
        sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out))
    n = 32 * w * (1 if same else r)
    x = np.fromfile(fin, np.uint32).reshape(n, 14); y = np.fromfile(ref, np.uint32).reshape(n, 8)
    os.remove(fin); os.remove(ref)
    live = np.arange(n) % 32 < active
    x, y, idle = x[live], y[live], x[~live]
    h = y[:, 0] == 1
    bad = int((x[:, 13] == 0x77777777).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad or (len(idle) and (idle[:, 13] != 0x77777777).any()): sys.exit('STOP: %d wrong or unstored rays, or a masked lane stored (%s)' % (bad, out))
    if float(h.mean()) != (1.0 if scene == 'tri1' else 0.0): sys.exit('STOP: hit fraction %f (%s)' % (h.mean(), out))
    sessions = float((K - x[:, 13].astype(np.int64)).mean())
    ms = [l['ms'] for l in j['launches']]
    res = dict(kind=kind, warps=w, rays_per_lane=r, scene=scene, active=active, rays=active * w * r, sessions=sessions, ms=st.median(ms[1:] or ms), launch_ms=ms, hit=float(h.mean()), file=out)
    if ncu:
        t = open(out[:-5] + '.csv').read(); rr = list(csv.reader(io.StringIO(t[t.index('"ID"'):])))
        res['counts'] = [{a: float(b.replace(',', '')) for a, b in zip(rr[0], row) if a.startswith(('sm__', 'l1tex__', 'lts__'))} for row in rr[2:] if row and row[0].isdigit()][-1]
    return res


def first():
    """Every build, one launch of each of its cases (hit and miss), before any timing."""
    for c in cases():
        x = run(c, 'first', repeat=1)
        print(tag(c), 'ok: sessions %.2f, %.2f ms, %.1f rays/us' % (x['sessions'], x['ms'], x['rays'] / x['ms'] / 1000), flush=True)


def go():
    res = []
    for rep in range(3):
        for c in cases():
            res.append(dict(run(c, 'go%d' % rep), rep=rep))
        print('rep', rep, 'ok', flush=True)
    f = '%s/summary_%s.json' % (RAW, C.stamp())
    json.dump(res, open(f, 'x')); report([f])


def ncu():
    m = 'sm__cycles_elapsed.avg.per_second,l1tex__data_pipe_lsu_wavefronts.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,lts__t_sectors_op_write.sum,lts__t_sectors_op_read.sum'
    res = [run((k, 20, 256, 'par:16:s', 32), 'ncu', repeat=2, ncu=m) for k in KIND]
    f = '%s/ncu_%s.json' % (RAW, C.stamp()); json.dump(res, open(f, 'x'), indent=1)
    for x in res:
        print(x['kind'], x['rays'], {a: b for a, b in x['counts'].items()})


def report(files):
    res = [x for f in files for x in json.load(open(f))]
    print('%-5s %3s %5s %-9s %3s %9s %13s %12s %12s' % ('kind', 'W', 'rays', 'scene', 'act', 'rays/us', 'min..max', 'TTUGO/us', 'TTULD/us'))
    for c in cases():
        rr = [x for x in res if (x['kind'], x['warps'], x['rays_per_lane'], x['scene'], x['active']) == c]
        if not rr: continue
        v = [x['rays'] / x['ms'] / 1000 for x in rr]
        go_ = st.median(v) * rr[0]['sessions'] / c[4]
        print('%-5s %3d %5d %-9s %3d %9.1f %6.1f..%5.1f %12.2f %12.2f' % (c[0], c[1], c[2], c[3], c[4], st.median(v), min(v), max(v), go_, 6 * go_))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'report': report(sys.argv[2:])
    else: dict(build=build, gate=gate, first=first, go=go, ncu=ncu)[cmd]()
