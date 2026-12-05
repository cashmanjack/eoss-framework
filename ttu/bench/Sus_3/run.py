"""F540's sustained TPC sibling cases with F643's 16 byte record kernel (predictions: model/predictions_sus3.md). RTX 6000 Ada, GPU 1.
Kernels: old = Sus_1's loop kernel (56 B stored per ray); coal = --coal --smfilter --regs 96 (one 16 B record per ray). Same traversal group, rays, warps (20), rays per lane (64), placements.
Stage gate: stage 1 only after stagegate.suite has run every stage 0 case of that build. Every ray is compared with OptiX. Stop at the first fault, hang or wrong result.

    run.py build | gate | first | go | report FILE"""
import importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import common as C  # noqa: E402
import stagegate  # noqa: E402


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


S1 = load('sus1', os.path.join(HERE, '..', 'Sus_1', 'run.py'))      # scenes and ray files of F540
T = load('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py'))
TOP = '/dev/shm/sus3'; RAW = os.path.join(ROOT, 'notes', 'sus3'); S1.TOP = TOP
WRAP = os.path.join(C.S3, 'run.py'); G, K, R = 72, 32, int(os.environ.get('SUS3_R', 64))       # SUS3_R=128: the length check (identical hit and s 0.02 only)
S1.rounds = lambda scene: R
if R != 64: TOP = '%s_r%d' % (TOP, R); S1.TOP = TOP
KERN = {'old': ['--regs', '72'], 'coal': ['--regs', '96', '--coal']}
PLACES = [('solo', '0,0'), ('sib', '0,1'), ('other', '0,2')]
CASES = [(S1.PAR, 0.0)] + [(S1.SOUP, s) for s in (0.0, 0.02, 0.1, 0.4, 1.0)]
VAR = ['tri1', 'par:1024:s']                                       # the hit ray and the miss ray of the variant rule (one warp)
if R != 64: CASES = CASES[1:3]


def binp(kern, w, stage): return '%s/b/%s_w%d_s%d' % (TOP, kern, w, stage)


def build():
    os.makedirs(TOP + '/b')                                          # a new directory only
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', C.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/b/setup3_dev.ptx', C.S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    open(TOP + '/b/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for kern, flags in KERN.items():
        for w in (1, 20):
            for stage in (0, 1):
                out = binp(kern, w, stage)
                p = subprocess.run([C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--slim', '--remap', '--compact-out', '--max-out', '61', '--loop', str(K),
                                    '--outer', str(R), '--stride', str(G * 32 * w * 96), '--smfilter', '--out', out] + flags, capture_output=True, text=True, env=C.ENV)
                if p.returncode: sys.exit(p.stdout[-2000:] + p.stderr[-2000:])
                c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
                if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
                print(os.path.basename(out), 'check_seq ALL PASS', flush=True)


def rays(scene, s, w):
    # S1 names ray files by scene, s and warps only; each R has its own directory
    if scene in VAR:
        f = '%s/rays_var_w%d.bin' % (TOP, w)
        if not os.path.exists(f): np.tile(np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4'), (R * G * 32 * w, 1)).tofile(f)
        return f
    return S1.rayfile(scene, s, w, 'same')


def args(scene, s, w, sms, repeat, dump):
    ex = ['--scene', scene, '--warps', str(w), '--blockrays', '--slim', '--loop', '--blocks', str(G), '--outer', str(R), '--repeat', str(repeat), '--quick', '--sms', sms]
    if scene.startswith(('soup', 'tri1')): ex.append('--gopaque')
    if dump: ex += ['--dump-final', dump[0], '--dump-ref', dump[1]]
    return ex


def host(kern): return ['--coal'] if kern == 'coal' else []


def mine(w):
    return [(sc, 0.0, '0,0') for sc in VAR] if w == 1 else [(sc, s, sms) for sc, s in CASES for _, sms in PLACES]


def gate():
    for kern in KERN:
        for w in (1, 20):
            s0 = binp(kern, w, 0)
            cases = [(s0, ['file:' + rays(sc, s, w), 'zero', '%s/s0_%s_w%d_%s.json' % (RAW, kern, w, C.stamp())] + args(sc, s, w, sms, 2, None) + host(kern)) for sc, s, sms in mine(w)]
            got = stagegate.suite(binp(kern, w, 1), cases, WRAP, env=C.ENV)
            print('stage 0 passed', kern, w, got, flush=True)


def run(label, kern, scene, s, w, sms, repeat=4):
    C.idle()
    out = '%s/%s_%s_w%d_%s_%g_%s_%s.json' % (RAW, label, kern, w, scene.replace(':', ''), s, sms.replace(',', ''), C.stamp())
    fin, ref = '%s/fin_%d.bin' % (TOP, os.getpid()), '%s/ref_%d.bin' % (TOP, os.getpid())
    for f in (fin, ref):
        if os.path.exists(f): os.remove(f)
    p = subprocess.run([C.VENV, WRAP, binp(kern, w, 1), 'file:' + rays(scene, s, w), 'zero', out] + args(scene, s, w, sms, repeat, (fin, ref)) + host(kern), capture_output=True, text=True, env=C.ENV, timeout=90)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out))
    a = np.fromfile(fin, np.uint32).reshape(R, G, 32 * w, 14); r = np.fromfile(ref, np.uint32).reshape(R, G, 32 * w, 8)
    os.remove(fin); os.remove(ref)
    ran = sorted({S1.BLOCK_OF_SM[int(v)] for v in sms.split(',')})
    done = [b for b in range(G) if (a[0, b, :, 13] != 0x77777777).any()]
    if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done, ran, out))
    x, y = a[:, ran].reshape(-1, 14), r[:, ran].reshape(-1, 8)
    h = y[:, 0] == 1
    bad = int((x[:, 13] == 0x77777777).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad: sys.exit('STOP: %d wrong or unstored rays (%s)' % (bad, out))
    ms = [l['ms'] for l in j['launches']]
    res = dict(kern=kern, scene=scene, s=s, w=w, sms=sms, rays=len(x), hit=float(h.mean()), ms=st.median(ms[1:] or ms), launch_ms=ms, sessions=float((K - x[:, 13].astype(np.int64)).mean()), file=out)
    keep = np.column_stack([x[:, 0] & 1, np.where(h, x[:, 3] & 0x1fffffff, 0), np.where(h, x[:, 4], 0), x[:, 13]])
    return res, keep


def first():
    """One warp, hit ray and miss ray, old then new: results equal ray by ray (hit, primitive, t, sessions; the 16 byte record stores no u, v). Then every case once on both kernels."""
    for scene in VAR:
        a, ka = run('var', 'old', scene, 0.0, 1, '0,0', 2); b, kb = run('var', 'coal', scene, 0.0, 1, '0,0', 2)
        if not np.array_equal(ka, kb) or a['hit'] != (1.0 if scene == 'tri1' else 0.0): sys.exit('STOP: variant differs from base on %s (hit %s)' % (scene, a['hit']))
        print('variant == base on %s: %d rays, hit %.0f, sessions %.2f / %.2f' % (scene, a['rays'], a['hit'], a['sessions'], b['sessions']), flush=True)
    for sc, s in CASES:
        for _, sms in PLACES:
            ks = {}
            for kern in KERN:
                x, ks[kern] = run('first', kern, sc, s, 20, sms, 1)
                print(kern, sc, s, sms, 'ok: hit %.2f, sessions %.2f, %.2f ms' % (x['hit'], x['sessions'], x['ms']), flush=True)
            if not np.array_equal(ks['old'], ks['coal']): sys.exit('STOP: the two kernels differ on %s %g %s' % (sc, s, sms))


def go():
    res = []
    for rep in range(3):
        for sc, s in CASES:
            for where, sms in PLACES:
                for kern in KERN:
                    res.append(dict(run('go%d' % rep, kern, sc, s, 20, sms)[0], where=where, rep=rep))
        print('rep', rep, 'ok', flush=True)
    f = '%s/summary_r%d_%s.json' % (RAW, R, C.stamp()); json.dump(res, open(f, 'x')); report(f)


def report(f):
    res = json.load(open(f))
    for sc, s in CASES:
        line = '%-11s s %-5g hit %.2f |' % (sc, s, [x for x in res if x['scene'] == sc and x['s'] == s][0]['hit'])
        for kern in KERN:
            def rr(w): return [x['rays'] / x['ms'] / 1000 for x in sorted(res, key=lambda y: y['rep']) if (x['kern'], x['scene'], x['s'], x['where']) == (kern, sc, s, w)]
            solo = st.median(rr('solo'))
            line += ' %s: one SM %.1f rays/us (%.1f..%.1f)' % (kern, solo, min(rr('solo')), max(rr('solo')))
            for w in ('sib', 'other'): v = [z / solo for z in rr(w)]; line += ', %s %.2f (%.2f..%.2f)' % (w, st.median(v), min(v), max(v))
            line += ' |'
        print(line)
    for kern in KERN: print(kern, 'launch ms range', min(x['ms'] for x in res if x['kern'] == kern), max(x['ms'] for x in res if x['kern'] == kern))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    if sys.argv[1] == 'report': report(sys.argv[2])
    else: dict(build=build, gate=gate, first=first, go=go)[sys.argv[1]]()
