"""OMM4=1 (with OMM2_TOP=/dev/shm/omm4): 4 state micromaps (model/predictions_omm4.md), setup3 --omm4; everything else as the 2 state run (F700).
Omm_2 (predictions: model/predictions_omm_triton.md, part 2): session behavior on opacity micromap GAS with our own checked loop kernel (light `new` build of TPCFast_1, OptiX group copy, unchanged; NO new TTU sequence type).
setup3's new host option --omm L (host code only) builds a 2 state micromap array (unknown = opaque) on the soup GAS; the OptiX reference of setup3 uses the same GAS (geometry flag DISABLE_ANYHIT via --gopaque, pipeline flag allowOpacityMicromaps).
RTX 6000 Ada, GPU 1. Stage gate before stage 1; every ray of the last launch compared with OptiX (hit, primitive, t). Smallest launch first: one block, coherent hit / hole / miss rays, then random rays, then 35 SMs.

    run.py build | rays | gate | var | go REPS         (/usr/bin/python3; CONC6_R = 128)"""
import importlib.util, json, os, shutil, statistics as st, subprocess, sys, time
os.environ['CONC6_R'] = '128'
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('c6', os.path.join(HERE, '..', 'Conc_6', 'run.py')); C6 = importlib.util.module_from_spec(sp); sp.loader.exec_module(C6)
M, C, R, W = C6.M, C6.C, C6.R, int(os.environ.get('OMM2_W', C6.W))   # OMM2_W=1: one warp per block (own build directory OMM2_TOP)
NB, L = 142, 32 * W
TOP = os.environ.get('OMM2_TOP', '/dev/shm/omm2'); RAW = TOP + '/raw'; M.TOP = TOP; M.G = NB; M.RAW = RAW; C6.TOP = TOP; C6.RAW = RAW; FILL = 0x77777777; K = M.K
OD = TOP + '/ommw'; WORDS_OMM = os.path.join(C.ROOT, 'notes', 'flagenc', 'store_words_omm_0x11400.txt')
def bp(stage, omm): return ('%s/new_s%d' % (OD, stage)) if omm else M.binp('new', stage)
OMMC = os.path.join(C.ROOT, 'ttu', 'bench', 'Omm_1', 'omm_bary.cpp')
LEVELS = (2, 4, 6)


def build():
    os.makedirs(TOP); os.makedirs(RAW)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/setup3', C.S3 + '/setup3.cu', OMMC, '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/setup3_dev.ptx', C.S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    open(TOP + '/words.txt', 'w').write(' '.join(M.T.words_of('none')) + '\n')
    R_, new, flags, _, regs = M.KIND['new']
    for stage in (0, 1):
        out = M.binp('new', stage)
        cmd = [C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--slim', '--remap', '--compact-out', '--regs', str(regs), '--max-out', '61', '--loop', str(M.K), '--outer', str(R_),
               '--stride', str(NB * L * 96), '--smfilter', '--out', out] + flags
        p = subprocess.run(cmd, capture_output=True, text=True, env=C.ENV)
        if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
        c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('new stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)
    # copy with the setup words made for the pipeline word 0x11400 (allowOpacityMicromaps): same binaries (same sha256), own words.txt
    os.makedirs(OD)
    for f in os.listdir(TOP):
        if f.startswith('new_s') or f == 'setup3_dev.ptx': shutil.copy(TOP + '/' + f, OD + '/' + f)
    w = [l.split() for l in open(WORDS_OMM) if l.split()[0] == 'none'][0]; assert w[1] == 'True'
    open(OD + '/words.txt', 'w').write(' '.join(x for x in w[2:] if x != '|') + '\n')


def tri1_points():
    """vertices of soup:1 (stage 0 build, no TTU, --dump-tris), then three rays along the triangle normal: through (0.8, 0.1) barycentric (outside every hole: opaque), through (1/3, 1/3) (the hole centre: transparent), and one that misses."""
    f = TOP + '/tris1.bin'
    if not os.path.exists(f):
        r = TOP + '/probe_rays.bin'; np.tile(np.array([0, 0, -5, 0, 0, 0, 1, 1e16], '<f4'), (R * NB * L, 1)).tofile(r)
        p = subprocess.run([C.VENV, M.WRAP, M.binp('new', 0), 'file:' + r, 'zero', RAW + '/probe_%s.json' % C.stamp(), '--scene', 'soup:1', '--gopaque', '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(NB), '--coal', '--outer', str(R), '--no-ttu', '--dump-tris', f, '--sms', '0,0'], capture_output=True, text=True, env=C.ENV, timeout=300)
        if p.returncode or 'exit 0' not in p.stdout: sys.exit('STOP probe\n' + p.stdout[-2000:] + p.stderr[-1000:])
        os.remove(r)
    t = np.fromfile(f, '<f4').reshape(-1, 3, 3)[0].astype(np.float64)
    return t


def rays():
    n = R * NB * L; t = tri1_points(); nrm = np.cross(t[1] - t[0], t[2] - t[0]); nrm /= np.linalg.norm(nrm)
    def through(u, v):
        pnt = t[0] * (1 - u - v) + t[1] * u + t[2] * v; return np.array([*(pnt - 2 * nrm), 0, *nrm, 1e16], '<f4')
    sets = {'corner': through(0.8, 0.1), 'hole': through(1 / 3, 1 / 3), 'away': np.array([*(t[0] + 50), 0, *nrm, 1e16], '<f4')}
    for tag, one in sets.items():
        with open('%s/rays_%s.bin' % (TOP, tag), 'xb') as o: np.tile(one, (n, 1)).astype('<f4').tofile(o)
    with open(TOP + '/rays_rnd.bin', 'xb') as o: C6.make_rays(n, seed=2026).astype('<f4').tofile(o)


def args(scene, omm, sms, repeat):
    return ['--scene', scene, '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(NB), '--repeat', str(repeat), '--quick', '--sms', '0,0', '--sm-set', sms, '--coal', '--outer', str(R), '--gopaque'] + ((['--omm', str(omm)] + (['--omm4'] if os.environ.get('OMM4') else [])) if omm else [])


def smset(n): return ','.join(str(2 * b) for b in range(n))


CASES = [('corner', 'soup:1'), ('hole', 'soup:1'), ('away', 'soup:1')]


def gate():
    t = time.time()
    for grp in ((0,), LEVELS):   # the plain GAS with the old words, then the micromap GAS with the new words (own directory, same binary)
        s0, s1 = bp(0, grp[0]), bp(1, grp[0]); cases = []
        for tag, scene in CASES + [('rnd', 'soup:100000')]:
            for omm in grp:
                for n in (1, 35): cases.append((s0, ['file:%s/rays_%s.bin' % (TOP, tag), 'zero', '%s/s0_%s_%d_%d_%s.json' % (RAW, tag, omm, n, C.stamp())] + args(scene, omm, smset(n), 2)))
        k = M.stagegate.suite(s1, cases, M.WRAP, env=C.ENV); print('stage 0 passed, %d cases, %.0f s' % (k, time.time() - t), flush=True)


def run(label, tag, scene, omm, n, repeat):
    C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); fin, ref = '%s/fin_%s.bin' % (TOP, C.stamp()), '%s/ref_%s.bin' % (TOP, C.stamp())
    p = subprocess.run([C.VENV, M.WRAP, bp(1, omm), 'file:%s/rays_%s.bin' % (TOP, tag), 'zero', out] + args(scene, omm, smset(n), repeat) + ['--dump-final', fin, '--dump-ref', ref], capture_output=True, text=True, env=C.ENV, timeout=120)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    a = np.fromfile(fin, np.uint32).reshape(R, NB, L, 14); r = np.fromfile(ref, np.uint32).reshape(R, NB, L, 8); os.remove(fin); os.remove(ref)
    if n == 1: np.save('%s/words_%s_%s_%d.npy' % (RAW, label, tag, omm), a[:, 0])   # raw 14 result words per ray, 1 block (kept for the word comparison)
    ran = list(range(n)); done = [b for b in range(NB) if (a[0, b, :, 13] != FILL).any()]
    if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done[:6], ran[:6], out))
    x, y = a[:, ran].reshape(-1, 14), r[:, ran].reshape(-1, 8); h = y[:, 0] == 1
    miss = ((x[:, 0] & 1) != y[:, 0]); bad_prim = ((x[h, 3] & 0x1fffffff) != y[h, 2]); bad_t = (np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4'))
    bad = int((x[:, 13] == FILL).sum()) + int(miss.sum()) + int(bad_prim.sum()) + int(bad_t.sum())
    j = json.load(open(out)); ms = [l['ms'] for l in j['launches']]
    if bad: sys.exit('STOP: %d wrong rays (hit flag %d, primitive %d, t %d) of %d, first %s (%s)' % (bad, miss.sum(), bad_prim.sum(), bad_t.sum(), len(x), np.flatnonzero(miss)[:3], out))
    ses = (K - x[:, 13].astype(np.int64))
    return dict(tag=tag, scene=scene, omm=omm, blocks=n, rays=len(x), ms=st.median(ms[1:] or ms), rays_per_us=len(x) / st.median(ms[1:] or ms) / 1000, hit=float(h.mean()), sessions=float(ses.mean()), sessions_max=int(ses.max()), sessions_hist=np.bincount(ses, minlength=8)[:8].tolist(), wrong=0, file=os.path.basename(out))


def var():
    """one block: hit (corner), hole centre (transparent) and miss rays on the one triangle scene, plain then micromap at each level."""
    for tag, scene in CASES:
        for omm in (0,) + LEVELS:
            x = run('var', tag, scene, omm, 1, 2)
            print('variant %-6s omm %d: %d rays equal OptiX, hit fraction %.2f, sessions per ray %.2f' % (tag, omm, x['rays'], x['hit'], x['sessions']), flush=True)


def go(reps):
    res, f = [], '%s/summary_%s.json' % (RAW, C.stamp())
    for n in (1, 35):
        for rep in range(int(reps)):
            for omm in (0,) + LEVELS:
                x = run('go%d' % rep, 'rnd', 'soup:100000', omm, n, 8); x['rep'] = rep; res.append(x)
                print('%2d SM rep %d omm %d: %.1f rays/us, hit %.3f, sessions per ray %.3f (max %d, hist %s), %d rays equal OptiX' % (n, rep, omm, x['rays_per_us'], x['hit'], x['sessions'], x['sessions_max'], x['sessions_hist'], x['rays']), flush=True)
    json.dump(res, open(f, 'x'))


if __name__ == '__main__':
    cmd = sys.argv[1]
    go(sys.argv[2]) if cmd == 'go' else {'build': build, 'rays': rays, 'gate': gate, 'var': var}[cmd]()
