"""Sustained TPC sibling rate by hit path (predictions: model/sibhit/predictions.md). The Sus_1 persistent loop kernel (OptiX group copy, check_seq), one pair of
builds (20 warps, 64 rounds); variants differ only in the ray flag store words, the geometry flag, the scene and the rays. Stage gate: stage 1 runs only after
stagegate.suite has run every variant's stage 0. Every ray of every running block is compared with OptiX. RTX 4090, GPU 1.

    run.py build | gate | first [NAMES] | go [NAMES] | report FILE...        (stop at the first fault, hang or wrong result)"""
import importlib.util, json, os, shutil, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import common as C  # noqa: E402
import stagegate  # noqa: E402


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


S = load('sus1', os.path.join(HERE, '..', 'Sus_1', 'run.py'))
T = load('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py'))
TOP = '/dev/shm/sus2'; RAW = os.path.expanduser('~/eoss/notes/tethys/sus2'); WRAP = os.path.join(C.S3, 'run.py')
G, W, R, K = 65, 20, 64, 32            # 128 SM GPU: block 64 lands on SM 1 (sus4090.py)
BLOCK_OF_SM = {0: 0, 1: 64, 2: 1}
LAYERS = 'tris:%s/layers64.bin' % TOP
RAYS = {'miss': (0.7, 0.6), 'last': (-0.7, 0.6), 'first': (0.0, -0.27)}
# name: (scene, ray set, opaque, flag words)
V = {'par_miss': ('par:256:s', 'par', False, 'none'), 'soup_hit': ('soup:200000', 'soup', True, 'none'),
     'miss': (LAYERS, 'miss', True, 'none'), 'last': (LAYERS, 'last', True, 'none'), 'first': (LAYERS, 'first', True, 'none'),
     'last_term': (LAYERS, 'last', True, 'TERMINATE'), 'first_term': (LAYERS, 'first', True, 'TERMINATE'),
     'miss_nonop': (LAYERS, 'miss', False, 'none'), 'last_nonop': (LAYERS, 'last', False, 'none'), 'first_nonop': (LAYERS, 'first', False, 'none'),
     **{'par%d' % n: ('par:%d:s' % n, 'par', False, 'none') for n in (4, 16, 64)}}
HIT = {'par_miss': 0.0, 'miss': 0.0, 'miss_nonop': 0.0, 'last': 1.0, 'first': 1.0, 'last_term': 1.0, 'first_term': 1.0, 'last_nonop': 1.0, 'first_nonop': 1.0, 'soup_hit': None, 'par4': 0.0, 'par16': 0.0, 'par64': 0.0}
PLACES = [('solo', '0,0'), ('sib', '0,1'), ('other', '0,2')]


def binp(flag, stage):
    return '%s/%s/loop_s%d' % (TOP, flag, stage)


def rayfile(kind):
    return '%s/rays_%s.bin' % (TOP, kind)


def build():
    os.makedirs(TOP)                                    # a new directory only
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', C.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', C.S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    for stage in (0, 1):
        out = '%s/loop_s%d' % (TOP, stage)
        p = subprocess.run([C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--slim', '--remap', '--compact-out', '--regs', '72', '--max-out', '61',
                            '--loop', str(K), '--outer', str(R), '--stride', str(G * 32 * W * 96), '--smfilter', '--out', out], capture_output=True, text=True, env=C.ENV)
        if p.returncode: sys.exit(p.stdout[-2000:] + p.stderr[-2000:])
        c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16])
    for flag in ('none', 'TERMINATE'):
        d = TOP + '/' + flag; os.makedirs(d)
        open(d + '/words.txt', 'w').write(' '.join(T.words_of(flag)) + '\n'); shutil.copy(TOP + '/setup3_dev.ptx', d)
        for f in os.listdir(TOP):
            if f.startswith('loop_s'): shutil.copy(TOP + '/' + f, d)
    z = [0.05 * k for k in range(64)]
    tri = [[-.8, -.8, h, .8, -.8, h, 0, .8, h] for h in z[:63]] + [[-.8, -.8, z[63], -.8, .8, z[63], .8, .8, z[63]]]
    np.array(tri, '<f4').tofile(TOP + '/layers64.bin')
    n = R * G * 32 * W
    for kind, (x, y) in RAYS.items():
        np.tile(np.array([x, y, -1, 0, 0, 0, 1, 1e16], '<f4'), (n, 1)).tofile(rayfile(kind))
    np.tile(np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4'), (n, 1)).tofile(rayfile('par'))
    np.tile(S.base_rays(0.0, 1), (n, 1)).astype('<f4').tofile(rayfile('soup'))   # s = 0: one ray for everyone


def args(name, sms, dump, repeat):
    scene, ray, opaque, flag = V[name]
    ex = ['--scene', scene, '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(G), '--outer', str(R), '--repeat', str(repeat), '--quick', '--sms', sms]
    if opaque: ex.append('--gopaque')
    if dump: ex += ['--dump-final', dump[0], '--dump-ref', dump[1]]
    return ex


def gate():
    cases = [(binp(V[n][3], 0), ['file:' + rayfile(V[n][1]), 'zero', '%s/s0_%s_%s.json' % (RAW, n, C.stamp())] + args(n, '0,1', None, 2)) for n in V]
    print('stage 0 passed, %d cases' % stagegate.suite(binp('none', 1), cases, WRAP, env=C.ENV))


def run(tag, name, sms, repeat=4):
    C.idle()
    scene, ray, opaque, flag = V[name]
    out = '%s/%s_%s.json' % (RAW, tag, C.stamp())
    fin, ref = '%s/fin_%s.bin' % (TOP, C.stamp()), '%s/ref_%s.bin' % (TOP, C.stamp())
    p = subprocess.run([C.VENV, WRAP, binp(flag, 1), 'file:' + rayfile(ray), 'zero', out] + args(name, sms, (fin, ref), repeat), capture_output=True, text=True, env=C.ENV, timeout=90)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout:
        sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out))
    a = np.fromfile(fin, np.uint32).reshape(-1, 14).reshape(R, G, 32 * W, 14)
    r = np.fromfile(ref, np.uint32).reshape(R, G, 32 * W, 8)
    os.remove(fin); os.remove(ref)
    ran = sorted({BLOCK_OF_SM[int(x)] for x in sms.split(',')})
    done = [b for b in range(G) if (a[0, b, :, 13] != 0x77777777).any()]
    if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done, ran, out))
    x, y = a[:, ran].reshape(-1, 14), r[:, ran].reshape(-1, 8)
    h = y[:, 0] == 1
    bad = int((x[:, 13] == 0x77777777).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad: sys.exit('STOP: %d wrong or unstored rays (%s)' % (bad, out))
    if HIT[name] is not None and float(h.mean()) != HIT[name]: sys.exit('STOP: hit fraction %f for %s' % (h.mean(), name))
    ms = [l['ms'] for l in j['launches']]
    sess = K - x[:, 13].astype(np.int64)
    return dict(name=name, sms=sms, rays=len(ran) * 32 * W * R, ms=st.median(ms[1:] or ms), launch_ms=ms, hit=float(h.mean()), sessions=float(sess.mean()),
                prim=int(y[h, 2][0]) if h.any() else None, file=out)


def go(names):
    res = []
    for rep in range(3):
        for name in names:
            for where, sms in PLACES:
                res.append(dict(run('go_%s_%s_r%d' % (name, where, rep), name, sms), where=where, rep=rep))
        print('rep', rep, 'ok', flush=True)
    f = '%s/summary_%s.json' % (RAW, C.stamp())
    json.dump(res, open(f, 'x')); report([f])


def report(files):
    res = [x for f in files for x in json.load(open(f))]
    print('%-12s %6s %8s %12s %18s %18s' % ('variant', 'hit', 'sessions', 'one SM ray/us', 'sibling', 'two TPCs'))
    for name in [n for n in V if any(x['name'] == n for x in res)]:
        rr = [x for x in res if x['name'] == name]
        rate = lambda w: [x['rays'] / x['ms'] / 1000 for x in rr if x['where'] == w]
        base = st.median(rate('solo'))
        f = lambda w: '%.2f (%.2f to %.2f)' % (st.median(rate(w)) / base, min(rate(w)) / base, max(rate(w)) / base)
        ms = st.median([x['ms'] for x in rr if x['where'] == 'solo'])
        print('%-12s %6.2f %8.2f %12.1f %18s %18s   solo launch %.2f ms' % (name, rr[0]['hit'], rr[0]['sessions'], base, f('sib'), f('other'), ms))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'build': build()
    elif cmd == 'gate': gate()
    elif cmd == 'first':
        for name in sys.argv[2:] or V:
            x = run('first_%s' % name, name, '0,0', repeat=1)
            print(name, 'ok: hit %.2f prim %s sessions %.2f, %.2f ms' % (x['hit'], x['prim'], x['sessions'], x['ms']), flush=True)
    elif cmd == 'go': go(sys.argv[2:] or list(V))
    else: report(sys.argv[2:])
