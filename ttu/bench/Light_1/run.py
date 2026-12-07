"""Light_1 (predictions: model/predictions_light_tri.md): where the floor of our triangle loop kernel comes from and a light kernel. Builds differ in what the kernel itself stores and loads and in launch shape;
the traversal group is the same as SwRt_1's. Every ray is compared with OptiX's launch in the same process. RTX 6000 Ada GPU 1. Raw /dev/shm/light_raw (timestamped, never overwritten).
    /usr/bin/python3 run.py build KIND | gate KIND | small KIND | unit KIND SCENE RAYKIND [G W R]      (each step alone; set -o pipefail; never piped)
KIND: base | lean | coal | cld (coal, L1 allocating ray loads) | ch (coal, hoisted constants, regs 96) | chld"""
import json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'SwRt_1'))
import run as S  # noqa: E402   (SwRt_1: scenes, rays, compare, idle, stage gate helpers)
stagegate = S.stagegate
TOP = '/dev/shm/light'; RAW = '/dev/shm/light_raw'; K = 32
KINDS = {'base': ([], []), 'lean': (['--lean'], ['--lean']), 'coal': (['--coal'], ['--coal']), 'cld': (['--coal', '--lean-ld'], ['--coal']),
         'ch': (['--coal', '--hoist'], ['--coal']), 'chld': (['--coal', '--hoist', '--lean-ld'], ['--coal'])}
KINDS['chldR'] = (['--coal', '--hoist', '--lean-ld', '--ray32'], ['--coal', '--ray32'])   # F722: compact 32 byte rays (OptiX's layout), 64 bit ray loads
TINY = (1, 28, 1)
for _k in list(KINDS): KINDS[_k + 'P'] = KINDS[_k]   # 'P': the same build on a rays file in blocked order (warp w of the grid fires tiles w*R .. w*R+R-1 in its rounds), like OptiX's launch order
for _k in list(KINDS): KINDS[_k + 'S'] = (KINDS[_k][0] + ['--same-record'], KINDS[_k][1])   # 'S': every round of a lane reuses its record (F643's same record), one round of rays


def isS(kind): return kind.endswith('S')
def shape(g, kind=''): return g[0] * g[1] * 32 * (1 if isS(kind) else g[2])
def bpath(kind, g, stage): return '%s/b/%s_g%d_w%d_r%d_s%d' % (TOP, kind, g[0], g[1], g[2], stage)
def rayfile(var, rk, g):
    n = shape(g, var); f = '%s/rays_%s_%d%s.bin' % (TOP, rk, n, 'P' if var.endswith('P') else '')
    if not os.path.exists(f):
        r = S.rays(rk, n)
        if var.endswith('P'): r = r.reshape(g[0] * g[1], g[2], 32, 8).transpose(1, 0, 2, 3).reshape(n, 8)   # file tile k x (blocks x warps) + w holds original tile w x R + k
        r.tofile(f)
    return f


def build(kind, g):
    os.makedirs(TOP + '/b', exist_ok=True); os.makedirs(RAW, exist_ok=True)
    for f in ('setup3_dev.ptx', 'words.txt'):   # reuse F720's host build, device ptx and words
        if not os.path.exists(TOP + '/b/' + f): os.link(S.TOP + '/b/' + f, TOP + '/b/' + f)
    for stage in (0, 1):
        out = bpath(kind, g, stage)
        if os.path.exists(out): continue
        bf = KINDS[kind][0]
        cmd = [S.VENV, os.path.join(S.S3, 'build_patch.py'), '--stage', str(stage), '--bin', S.HOST, '--slim', '--remap', '--compact-out', '--regs', '96' if '--hoist' in bf else '72', '--max-out', '61', '--loop', str(K),
               '--outer', str(g[2]), '--stride', '0' if isS(kind) else str(g[0] * g[1] * 32 * (8 if '--ray32' in bf else 96)), '--out', out] + bf
        p = S.sh(cmd, env=S.ENV)
        if p.returncode: sys.exit(p.stdout + p.stderr)
        c = S.sh([S.VENV, os.path.join(S.S3, 'check_seq.py'), out], env=S.ENV)
        if 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('built', out, 'check_seq ALL PASS', flush=True)


def args(kind, g, scene, extra=()):
    return ['--scene', scene, '--gopaque', '--warps', str(g[1]), '--blockrays', '--slim', '--loop', '--blocks', str(g[0]), '--quick'] + ([] if isS(kind) else ['--outer', str(g[2])]) + KINDS[kind][1] + (['--noclear'] if os.environ.get('LIGHT_NOCLEAR') else []) + (['--optix-clear'] if os.environ.get('LIGHT_OXCLEAR') else []) + list(extra)


def gate(kind, g):
    cs = []
    for rk in ('rnd', 'cam'):
        out = '%s/s0_gate_%s_%s_g%d_%s.json' % (RAW, kind, rk, g[0], S.stamp())
        cs.append((bpath(kind, g, 0), ['file:' + rayfile(kind, rk, g), 'zero', out] + args(kind, g, 'soup:100000', ['--repeat', '1'])))
    k = stagegate.suite(bpath(kind, g, 1), cs, S.WRAP, env=S.ENV)
    print('gate %s %s: stage 0 %d cases, marker for %s' % (kind, g, k, stagegate.sha(bpath(kind, g, 1))[:12]), flush=True)


def runwrap(kind, g, rk, scene, label, extra, stage=1):
    S.idle(); out = '%s/%s_%s.json' % (RAW, label, S.stamp()); assert not os.path.exists(out)
    p = S.sh([sys.executable, S.WRAP, bpath(kind, g, stage), 'file:' + rayfile(kind, rk, g), 'zero', out] + args(kind, g, scene, extra), env=S.ENV, timeout=120)
    if p.returncode or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    return out, p.stdout


def small(kind, scene='soup:100000', w=28):
    """one block, 28 warps, one round (896 rays): rnd, cam, plus the hit ray (tri1) and miss ray (par:1024:s) of the variant rule; all against OptiX."""
    g = (1, w, 1)
    for sc, rk in ((scene, 'rnd'), (scene, 'cam'), ('tri1', 'rnd'), ('par:1024:s', 'rnd')):
        fin, ref = '%s/fin_s.bin' % TOP, '%s/ref_s.bin' % TOP
        for f in (fin, ref):
            if os.path.exists(f): os.remove(f)
        out, so = runwrap(kind, g, rk, sc, 'small_%s_%s' % (kind, rk), ['--repeat', '2', '--optix-repeat', '2', '--dump-final', fin, '--dump-ref', ref])
        c = S.compare(fin, ref, shape(g, kind)); print('small', kind, sc, rk, c, flush=True)
        if c['bad_hit'] or c['bad_t'] or c['bad_prim'] or c['unfinished'] or c['unstored']: sys.exit('STOP small launch differs from OptiX')


def unit(kind, scene, rk, g=(142, 28, 8), repeat=6):
    n = shape(g, kind); t_ = S.tag(scene)
    fin, ref = '%s/fin_%s.bin' % (TOP, t_), '%s/ref_%s.bin' % (TOP, t_)
    for f in (fin, ref):
        if os.path.exists(f): os.remove(f)
    out, so = runwrap(kind, g, rk, scene, 'unit_%s_%s_%s_g%d_w%d_r%d' % (kind, t_, rk, *g), ['--repeat', str(repeat), '--optix-repeat', str(repeat), '--dump-final', fin, '--dump-ref', ref])
    j = json.load(open(out)); ms = [l['ms'] for l in j['launches']][1:]; oms = j['optix_ms']
    c = S.compare(fin, ref, n)
    res = dict(kind=kind, scene=scene, raykind=rk, g=g, ours_ms=S.med(ms), ours_all=ms, optix_ms=S.med(oms), optix_all=oms, **c)
    json.dump(res, open('%s/res_%s_%s_%s_g%d_w%d_r%d_%s.json' % (RAW, kind, t_, rk, *g, S.stamp()), 'x'))
    print('%s %s %s G%d W%d R%d: ours %.4f ms, OptiX %.4f ms (%d rays) | wrong hit %d t %d prim %d unfinished %d rounds %.2f' % (kind, scene, rk, *g, res['ours_ms'], res['optix_ms'], n, c['bad_hit'], c['bad_t'], c['bad_prim'], c['unfinished'], c['rounds_mean']), flush=True)
    if c['bad_hit'] or c['bad_t'] or c['bad_prim'] or c['unfinished'] or c['unstored']: sys.exit('STOP differs from OptiX')
    os.remove(fin); os.remove(ref)
    return res


def matrix(kind='chld', g=(142, 16, 14), procs=3):
    """all six cells, procs processes each, alternating order; smallest launch first on every scene (one block, both ray kinds, hit and miss rays)."""
    for sc in S.SCENES:
        small(kind, sc, g[1])
    rows = []
    for ps in range(1, procs + 1):
        cells = [(sc, k) for sc in S.SCENES for k in ('rnd', 'cam')]
        for sc, k in (cells if ps % 2 else cells[::-1]):
            r = unit(kind, sc, k, g); r['proc'] = ps; rows.append(r)
    json.dump(rows, open('%s/matrix_%s_%s.json' % (RAW, kind, S.stamp()), 'x'))


if __name__ == '__main__':
    f, kind = sys.argv[1], sys.argv[2]
    g = tuple(int(x) for x in sys.argv[-3:]) if f in ('build', 'gate', 'unit') and len(sys.argv) >= (6 if f != 'unit' else 8) else None
    if f == 'build': [build(kind, x) for x in (((1, (g or (0, 28))[1], 1)), g or (142, 28, 8))]
    elif f == 'gate': [gate(kind, x) for x in (((1, (g or (0, 28))[1], 1)), g or (142, 28, 8))]
    elif f == 'small': small(kind, w=int(sys.argv[3]) if len(sys.argv) > 3 else 28)
    elif f == 'matrix': matrix(kind)
    elif f == 'unit': unit(kind, sys.argv[3], sys.argv[4], g or (142, 28, 8))

