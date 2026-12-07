"""SwRt_1 (predictions: model/predictions_sw_tri.md): triangle soups, closest hit. Unit side: our loop kernel (build_patch --loop 32 --outer R, as Throughput_6L) and OptiX in one setup3 process;
software side: swrt.cu (plain CUDA, own SAH BVH, a DIFFERENT tree from OptiX's). RTX 6000 Ada GPU 1. Raw files /dev/shm/swrt_raw (timestamped, never overwritten).
    /usr/bin/python3 run.py setup | build | gate | small | unit SCENE KIND | sw ... | report         (each step alone, never chained through a pipe; set -o pipefail)
SCENE: soup:100000 | soup:1000000 | soup:8000000; KIND: rnd | cam. Every GPU run goes through setup3/run.py (check_seq marker, stage 0 marker, idle GPU, timeout -k 2 30)."""
import json, os, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
S3 = os.path.join(ROOT, 'ttu', 'harness', 'setup3'); sys.path.insert(0, S3); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, os.path.join(HERE, '..', 'Memory_4'))
import stagegate  # noqa: E402
from prep import make_rays  # noqa: E402
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); WRAP = os.path.join(S3, 'run.py')
TOP = '/dev/shm/swrt'; RAW = '/dev/shm/swrt_raw'; HOST = TOP + '/h/setup3'
ENV = dict(os.environ, TTU_GPU='1', CUDA_HOME=os.path.expanduser('~/opt/cuda-12.8')); ENV.pop('CUDA_VISIBLE_DEVICES', None)
ENV['PATH'] = ENV['CUDA_HOME'] + '/bin:' + ENV['PATH']; ENV['LD_LIBRARY_PATH'] = ENV['CUDA_HOME'] + '/lib64:' + ENV.get('LD_LIBRARY_PATH', '')
LANES = 28 * 32; K = 32; BIG = (142, 8); TINY = (1, 1)
SCENES = ['soup:100000', 'soup:1000000', 'soup:8000000']
med = st.median


def stamp(): return time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (time.time_ns() // 1000 % 1000000)
def sh(cmd, **kw): return subprocess.run(cmd, capture_output=True, text=True, **kw)
def tag(s): return s.replace(':', '')
def bpath(stage, g): return '%s/b/loop_g%d_r%d_s%d' % (TOP, g[0], g[1], stage)


def idle():
    r = sh(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'])
    if r.returncode or r.stdout.strip(): sys.exit('STOP: GPU not empty: %r' % r.stdout)


def rays(kind, n):
    if kind == 'rnd': return make_rays(n)
    W, H = 1024, 996
    assert W * H == n or n <= W * H
    px = np.arange(W * H); tile = px // 32; lane = px % 32
    tx, ty = tile % (W // 8), tile // (W // 8); i = tx * 8 + lane % 8; j = ty * 4 + lane // 8   # 8 x 4 pixel tiles, one per warp
    o = np.array([0.13, -0.21, -3.0]); T = np.stack([-1.05 + 2.1 * (i + .5) / W, -1.05 + 2.1 * (j + .5) / H, np.full(len(i), 1.0)], 1)
    d = T - o; d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = np.zeros((W * H, 8), np.float32); r[:, 0:3] = o; r[:, 3] = 0; r[:, 4:7] = d; r[:, 7] = 1e16
    return r[:n]


def setup():
    for d in (TOP + '/h', TOP + '/b', RAW): os.makedirs(d, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', HOST, S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=ENV)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/h/setup3_dev.ptx', S3 + '/setup3_dev.cu'], check=True, env=ENV)
    sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem')); from run import words_of  # noqa: E402
    open(TOP + '/h/words.txt', 'w').write(' '.join(words_of('none')) + '\n')
    n = BIG[0] * LANES * BIG[1]
    for kind in ('rnd', 'cam'):
        f = '%s/rays_%s.bin' % (TOP, kind)
        if not os.path.exists(f): rays(kind, n).tofile(f)
    for f in ('setup3_dev.ptx', 'words.txt'):
        if not os.path.exists(TOP + '/b/' + f): os.link(TOP + '/h/' + f, TOP + '/b/' + f)
    print('setup done; rays', n)


def build(g):
    for stage in (0, 1):
        out = bpath(stage, g)
        p = sh([VENV, os.path.join(S3, 'build_patch.py'), '--stage', str(stage), '--bin', HOST, '--slim', '--remap', '--compact-out', '--regs', '72', '--max-out', '61', '--loop', str(K), '--outer', str(g[1]),
                '--stride', str(g[0] * LANES * 96), '--out', out], env=ENV)
        if p.returncode: sys.exit(p.stdout + p.stderr)
        c = sh([VENV, os.path.join(S3, 'check_seq.py'), out], env=ENV)
        if 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('built', out, 'check_seq ALL PASS', flush=True)


def rayfile(kind, g):
    n = g[0] * LANES * g[1]
    if g == BIG: return '%s/rays_%s.bin' % (TOP, kind)
    f = '%s/rays_%s_%d.bin' % (TOP, kind, n)
    if not os.path.exists(f): rays(kind, n).tofile(f)
    return f


def args(g, scene, extra=()):
    return ['--scene', scene, '--gopaque', '--warps', '28', '--blockrays', '--slim', '--loop', '--blocks', str(g[0]), '--outer', str(g[1]), '--quick'] + list(extra)


def gate():
    """stage 0 twin of each stage 1 build, on the smallest scene, both ray kinds (stage 0 runs no traversal unit instruction)."""
    for g in (TINY, BIG):
        cs = []
        for kind in ('rnd', 'cam'):
            out = '%s/s0_gate_%s_g%d_%s.json' % (RAW, kind, g[0], stamp())
            cs.append((bpath(0, g), ['file:' + rayfile(kind, g), 'zero', out] + args(g, 'soup:100000', ['--repeat', '1'])))
        k = stagegate.suite(bpath(1, g), cs, WRAP, env=ENV)
        print('G %d R %d: stage 0 %d cases, marker for %s' % (g[0], g[1], k, stagegate.sha(bpath(1, g))[:12]), flush=True)


def runwrap(binp, kind, g, scene, label, extra):
    idle()
    out = '%s/%s_%s.json' % (RAW, label, stamp()); assert not os.path.exists(out)
    p = sh([sys.executable, WRAP, binp, 'file:' + rayfile(kind, g), 'zero', out] + args(g, scene, extra), env=ENV, timeout=120)
    if p.returncode or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    return out, p.stdout


def compare(fin, ref, n):
    a = np.fromfile(fin, dtype=np.uint32).reshape(-1, 14); r = np.fromfile(ref, dtype=np.uint32).reshape(-1, 8)
    assert len(a) == n == len(r), (len(a), n, len(r))
    hit, rhit = a[:, 0] != 0, r[:, 0] != 0; t, rt = np.abs(a[:, 4].view(np.float32)), r[:, 1].view(np.float32); prim = (a[:, 3] & 0x1fffffff).astype(np.int64); both = hit & rhit
    rounds = K - a[:, 13].astype(np.int64)
    return dict(rays=n, hits=int(rhit.sum()), bad_hit=int((hit != rhit).sum()), bad_t=int((both & (t != rt)).sum()), bad_prim=int((both & (prim != r[:, 2].astype(np.int64))).sum()),
                unfinished=int((a[:, 13] == 0).sum()), unstored=int((a[:, 13] == 0x77777777).sum()), rounds_mean=float(rounds.mean()), rounds_max=int(rounds.max()))


def small():
    """smallest launch first: one block (896 rays), stage 1, soup 100k, both ray kinds, all 896 rays against OptiX."""
    for kind in ('rnd', 'cam'):
        fin, ref = '%s/fin_small_%s.bin' % (TOP, kind), '%s/ref_small_%s.bin' % (TOP, kind)
        for f in (fin, ref):
            if os.path.exists(f): os.remove(f)
        out, so = runwrap(bpath(1, TINY), kind, TINY, 'soup:100000', 'small_%s' % kind, ['--repeat', '2', '--optix-repeat', '2', '--dump-final', fin, '--dump-ref', ref])
        c = compare(fin, ref, TINY[0] * LANES * TINY[1]); print('small', kind, c, flush=True)
        if c['bad_hit'] or c['bad_t'] or c['bad_prim'] or c['unfinished'] or c['unstored']: sys.exit('STOP small launch differs from OptiX')


def unit(scene, kind, repeat=6, energy=0):
    """full launch: G 142 x 896 lanes x R 8 rays: CUDA event time of our kernel and of OptiX on the same rays, every ray against OptiX; dumps tris and GAS (stage 0 twin first run only)."""
    g = BIG; n = g[0] * LANES * g[1]; t_ = tag(scene)
    tris = '%s/tris_%s.bin' % (TOP, t_); gasf = '%s/gas_%s.bin' % (TOP, t_)
    if not os.path.exists(tris):   # stage 0 run (no TTU code): triangles and the OptiX GAS bytes
        runwrap(bpath(0, g), kind, g, scene, 'dump_%s' % t_, ['--repeat', '1', '--dump-tris', tris, '--dump-gas', gasf])
    fin, ref = '%s/fin_%s_%s.bin' % (TOP, t_, kind), '%s/ref_%s_%s.bin' % (TOP, t_, kind)
    for f in (fin, ref):
        if os.path.exists(f): os.remove(f)
    out, so = runwrap(bpath(1, g), kind, g, scene, 'unit_%s_%s' % (t_, kind), ['--repeat', str(repeat), '--optix-repeat', str(repeat), '--dump-final', fin, '--dump-ref', ref] + (['--energy', str(energy)] if energy else []))
    j = json.load(open(out)); ms = [l['ms'] for l in j['launches']][1:]; oms = j['optix_ms']
    c = compare(fin, ref, n); os.replace(ref, '%s/ref_%s_%s.bin' % (TOP, t_, kind))
    res = dict(scene=scene, kind=kind, ours_ms=med(ms), ours_all=ms, optix_ms=med(oms), optix_all=oms, **c)
    en = [l for l in so.splitlines() if l.startswith('ENERGY')]
    if en: res['energy'] = json.loads(en[0][len('ENERGY '):])
    json.dump(res, open('%s/res_unit_%s_%s_%s.json' % (RAW, t_, kind, stamp()), 'x'))
    print('%s %s: ours %.4f ms, OptiX %.4f ms (%d rays) | vs OptiX wrong hit %d t %d prim %d | hits %d rounds %.2f max %d unfinished %d' % (scene, kind, res['ours_ms'], res['optix_ms'], n, c['bad_hit'], c['bad_t'], c['bad_prim'], c['hits'], c['rounds_mean'], c['rounds_max'], c['unfinished']), flush=True)
    if c['bad_hit'] or c['bad_t'] or c['bad_prim'] or c['unfinished'] or c['unstored']: sys.exit('STOP unit differs from OptiX')
    os.remove(fin)
    return res


SWRT = TOP + '/swrt'


def swrun(scene, kind, var, block=128, reps=11, energy=0, label='sw', leaf=None):
    """software tracer (plain CUDA, own SAH tree) on the same triangles and rays, every ray against OptiX's reference; up to 100 differing rays per million (0.01 percent, the predicted bound) are tolerated (float edge cases) and reported."""
    idle(); t_ = tag(scene); out = '%s/%s_%s_%s_v%d_b%d_%s.json' % (RAW, label, t_, kind, var, block, stamp()); assert not os.path.exists(out)
    env = dict(ENV, CUDA_VISIBLE_DEVICES='1', CUDA_DEVICE_ORDER='PCI_BUS_ID'); env.pop('TTU_GPU', None)
    if leaf: env['SWRT_LEAF'] = str(leaf)
    if os.environ.get('SWRT_NOCLEAR'): env['SWRT_NOCLEAR'] = '1'
    p = sh(['timeout', '-k', '2', '120', SWRT, '%s/tris_%s.bin' % (TOP, t_), '%s/rays_%s.bin' % (TOP, kind), '%s/ref_%s_%s.bin' % (TOP, t_, kind), out, str(var), str(block), str(reps), str(energy)], env=env)
    if p.returncode not in (0, 1) or not os.path.exists(out): sys.exit('STOP swrt %s:\n%s\n%s' % (out, p.stdout[-2000:], p.stderr[-2000:]))
    j = json.load(open(out)); bad = j['bad_hit'] + j['bad_prim'] + j['bad_t']
    if bad > 100 * j["rays"] / 1e6: sys.exit('STOP software differs from OptiX on %d rays (%s)' % (bad, out))
    j['tree_line'] = [l for l in p.stdout.splitlines() if l.startswith('tree:')]; j['ms_med'] = med(j['ms'][1:])
    return j


def sw_tune():
    """software variants (bit 1 shared stack head, bit 2 wide tree, bit 4 stored entry distance), block sizes and leaf sizes; random rays, 1M and 8M triangles, 2 processes per row."""
    rows = []
    for sc in SCENES[1:]:
        for ps in (1, 2):
            cfgs = [(v, 128, None) for v in range(8)] + [(3, 32, None), (3, 64, None), (3, 128, 1), (3, 128, 2), (3, 128, 3)]
            for v, b, lf in (cfgs if ps == 1 else cfgs[::-1]):
                j = swrun(sc, 'rnd', v, b, 11, 0, 'swtune', lf); rows.append(dict(scene=sc, variant=v, block=b, leaf=lf or 4, proc=ps, ms=j['ms'], nodes_per_ray=j['nodes_per_ray'], tri_tests=j['tri_tests_per_ray'], bad=j['bad_hit'] + j['bad_prim'] + j['bad_t']))
                print(sc, 'variant', v, 'block', b, 'leaf', lf or 4, 'median %.4f ms' % j['ms_med'], 'nodes/ray %.1f tests/ray %.1f' % (j['nodes_per_ray'], j['tri_tests_per_ray']), flush=True)
    json.dump(rows, open('%s/swtune_%s.json' % (RAW, stamp()), 'x'))


def timing():
    """3 processes per cell, alternating order: unit kernel + OptiX (one process), software variant 0 (binary, local stack) and the best variant 3 (wide, shared stack head)."""
    rows = []
    for ps in (1, 2, 3):
        cells = [(sc, k) for sc in SCENES for k in ('rnd', 'cam')]
        for sc, k in (cells if ps % 2 else cells[::-1]):
            u = unit(sc, k); r = dict(proc=ps, scene=sc, kind=k, ours_ms=u['ours_ms'], optix_ms=u['optix_ms'])
            for v in (0, 3):
                j = swrun(sc, k, v, 128, 11, 0, 'swtime'); r['sw%d_ms' % v] = j['ms_med']; r['sw%d_bad' % v] = j['bad_hit'] + j['bad_prim'] + j['bad_t']; r['sw%d_nodes' % v] = j['nodes_per_ray']; r['sw%d_tests' % v] = j['tri_tests_per_ray']
                r['tree'] = dict(binary=j['binary'], wide4=j['wide4'], build_s=j['build_s'])
            rows.append(r); print('proc %d %s %s: ours %.4f OptiX %.4f software v0 %.4f v3 %.4f ms' % (ps, sc, k, r['ours_ms'], r['optix_ms'], r['sw0_ms'], r['sw3_ms']), flush=True)
    json.dump(rows, open('%s/swtime_%s.json' % (RAW, stamp()), 'x'))


def sw_energy(secs=5):
    """energy per ray, same method both sides (NVML total energy counter before and after a back to back loop of full launches, synced every 20 launches), 2 processes per cell, gross."""
    rows = []
    for sc in SCENES:
        for k in ('rnd', 'cam'):
            for rep in (1, 2):
                idle(); u = unit(sc, k, 2, secs); e = u['energy']; n = u['rays']
                rows.append(dict(who='unit', scene=sc, kind=k, rep=rep, uJ_per_ray=e['mJ'] * 1e3 / (e['launches'] * n), W=e['mJ'] / 1e3 / e['s'], sm_mhz=e['sm_mhz_mean'], launches=e['launches']))
                j = swrun(sc, k, 3, 128, 3, secs, 'swenergy', 1); e = j['energy']   # best software: wide tree, shared head, one triangle per leaf
                rows.append(dict(who='software', scene=sc, kind=k, rep=rep, uJ_per_ray=e['mJ'] * 1e3 / (e['launches'] * n), W=e['mJ'] / 1e3 / e['s'], sm_mhz=e['sm_mhz_mean'], launches=e['launches']))
                print(sc, k, rep, 'unit %.4f uJ/ray %.0f W %.0f MHz | software %.4f uJ/ray %.0f W %.0f MHz' % (tuple(rows[-2][x] for x in ('uJ_per_ray', 'W', 'sm_mhz')) + tuple(rows[-1][x] for x in ('uJ_per_ray', 'W', 'sm_mhz'))), flush=True)
    json.dump(rows, open('%s/swenergy_%s.json' % (RAW, stamp()), 'x'))


def timing_leaf1():
    """software variant 3 with one triangle per leaf (best of the tuning sweep), same cells, 3 processes."""
    rows = []
    for ps in (1, 2, 3):
        cells = [(sc, k) for sc in SCENES for k in ('rnd', 'cam')]
        for sc, k in (cells if ps % 2 else cells[::-1]):
            j = swrun(sc, k, 3, 128, 11, 0, 'swtime1', 1)
            rows.append(dict(proc=ps, scene=sc, kind=k, sw3l1_ms=j['ms_med'], bad=j['bad_hit'] + j['bad_prim'] + j['bad_t'], nodes=j['nodes_per_ray'], tests=j['tri_tests_per_ray'], tree=dict(binary=j['binary'], wide4=j['wide4'], build_s=j['build_s'], tri_bytes=j['tri_bytes'])))
            print('proc %d %s %s: software v3 leaf 1 %.4f ms nodes/ray %.1f tests/ray %.1f' % (ps, sc, k, j['ms_med'], j['nodes_per_ray'], j['tri_tests_per_ray']), flush=True)
    json.dump(rows, open('%s/swtime1_%s.json' % (RAW, stamp()), 'x'))


if __name__ == '__main__':
    f = sys.argv[1]
    {'setup': setup, 'build': lambda: [build(g) for g in (TINY, BIG)], 'gate': gate, 'small': small, 'unit': lambda: unit(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:])), 'swtune': sw_tune, 'time': timing, 'energy': sw_energy, 'time1': timing_leaf1}[f]()
