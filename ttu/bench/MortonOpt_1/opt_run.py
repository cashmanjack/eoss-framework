"""MortonOpt_1 runner. eoss venv python; `set -o pipefail`, never piped into a following stage.
    opt_run.py gate [KIND...]    stage 0 suite per kernel (writes the stage 1 marker)
    opt_run.py g9                one warp, hit ray (tri1) and miss ray (par:1024:s): ind and seq against base and OptiX
    opt_run.py warp              32 soup rays: every pipeline on one warp against OptiX
    opt_run.py run SCENE TAG KIND ARM...   SCENE = soup | rung; one process (30 s limit) on the whole ray set
Raw files: /dev/shm/mopt/raw, timestamped, never overwritten."""
import json, os, struct, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import stagegate  # noqa: E402
WRAP = os.path.join(ROOT, 'ttu', 'harness', 'setup3', 'run.py')
TOP = '/dev/shm/mopt'; B = TOP + '/b'; RAW = TOP + '/raw'; DATA = '/dev/shm/saw/data'
ENV = dict(os.environ, TTU_GPU='1', CUDA_HOME=os.path.expanduser('~/opt/cuda-12.8'))
SCENES = {'soup': ('soup:8000000', DATA + '/f_rand_rays.bin', DATA + '/f_rand_ref.bin'), 'rung': ('tris:' + DATA + '/rungholt.tris', DATA + '/rg_cam3x_rays.bin', DATA + '/rg_cam3x_ref.bin')}
SETUP = ['--gopaque', '--warps', '1', '--blockrays', '--slim', '--loop', '--blocks', '1', '--quick', '--outer', '1', '--coal', '--ray32']
KINDS = ('base', 'ind', 'seq')


def stamp(): return time.strftime('%Y%m%dT%H%M%S') + '_%d' % (time.time_ns() % 1000000)


def rayfile(name, data):
    f = '%s/%s.bin' % (RAW, name)
    if not os.path.exists(f):
        with open(f, 'xb') as h: h.write(data)
    return f


def named():
    pk = lambda r: struct.pack('<8f', *r) * 32
    return {'hit': rayfile('rays_hit', pk((0, 0, -1, 0, 0, 0, 1, 1e16))), 'par': rayfile('rays_par', pk((0, 0, -2, 0, 0, 0, 1, 1e16))),
            'soup32': rayfile('rays_soup32', open(SCENES['soup'][1], 'rb').read(1024))}


def one(kind, rays, scene, label, mopt):
    out = '%s/%s_%s.json' % (RAW, label, stamp()); mo = '%s/%s_%s.jsonl' % (RAW, label, stamp())
    env = dict(ENV, MOPT_KIND=kind, MOPT_OUT=mo, MOPT_SEED='99', **mopt)
    p = subprocess.run([sys.executable, WRAP, '%s/%s_s1' % (B, kind), 'file:' + rays, 'zero', out, '--scene', scene] + SETUP, env=env, capture_output=True, text=True, timeout=120)
    lines = [x for x in p.stdout.splitlines() if x.startswith('MOPT') or x.startswith('exit ') or x.startswith('GPU ')]
    print(label, '\n  ' + '\n  '.join(lines), flush=True)
    if p.returncode: sys.exit('STOP %s: exit %d\n%s\n%s' % (label, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    L = [json.loads(x) for x in open(mo)]
    for x in L:
        if x.get('wrong') or x.get('unfinished') or x.get('differ'): sys.exit('STOP wrong rays: %s' % x)
    return L


def gate(kinds):
    n = named()
    for kind in kinds:
        s0, s1 = B + '/%s_s0' % kind, B + '/%s_s1' % kind
        cases = [(s0, ['file:' + n[r], 'zero', '%s/s0_%s_%s_%s.json' % (RAW, kind, r, stamp()), '--scene', sc] + SETUP) for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s'), ('soup32', 'soup:100000'))]
        # the kernel runs on its own indexed input (MOPT_ARMS), never on setup3's buffer: stage 0 then exercises the same loads and stores as stage 1
        env = dict(ENV, MOPT_KIND=kind, MOPT_ARMS='words', MOPT_RAYS=n['soup32'], MOPT_W='1', MOPT_SEED='99', MOPT_OUT='%s/s0words_%s_%s_PID.jsonl' % (RAW, kind, stamp()))
        k = stagegate.suite(s1, cases, WRAP, env=env)
        print('gate %s: stage 0 %d cases passed, marker for %s' % (kind, k, stagegate.sha(s1)[:12]), flush=True)


def g9():
    n = named()
    for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s')):
        got = {}
        for kind in KINDS:
            got[kind] = one(kind, n[r], sc, 'g9_%s_%s' % (kind, r), {'MOPT_ARMS': 'words', 'MOPT_RAYS': n[r]})
        for kind in ('ind', 'seq'):
            a, b = got['base'], got[kind]
            nw = 3 if kind == 'seq' else 4
            diff = sum(x['words'][:nw] != y['words'][:nw] for x, y in zip(a, b))
            wrong = sum(y['words'][0] != y['optix'][0] or (y['optix'][0] and (y['words'][1] & 0x1fffffff, y['words'][2] & 0x7fffffff) != (y['optix'][1], y['optix'][2])) for y in b)
            ids = kind == 'seq' and [y['words'][3] for y in b] != list(range(32))
            print('G9 %s %s: lanes differing from base %d of 32, wrong against OptiX %d, idx word bad %d; lane 0 %s base %s' % (r, kind, diff, wrong, ids, b[0]['words'], a[0]['words']), flush=True)
            if diff or wrong or ids: sys.exit('STOP G9 differs')


def warp():
    n = named()
    one('base', n['soup32'], 'soup:8000000', 'warp_base', {'MOPT_ARMS': 'ox_nat gnat gmo', 'MOPT_RAYS': n['soup32'], 'MOPT_W': '1', 'MOPT_REPS': '1'})
    for kind in ('ind', 'seq'):
        one(kind, n['soup32'], 'soup:8000000', 'warp_%s' % kind, {'MOPT_ARMS': 'nat K:mo:15 K:oct:4:hi K:oh:4:2:il', 'MOPT_RAYS': n['soup32'], 'MOPT_W': '1', 'MOPT_REPS': '1'})


def run(scene, tag, kind, arms):
    sc, rays, ref = SCENES[scene]
    one(kind, named()['soup32'], sc, '%s_%s_%s' % (scene, tag, kind), {'MOPT_ARMS': ' '.join(arms), 'MOPT_RAYS': rays, 'MOPT_REF': ref})


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    a = sys.argv[1:]
    if a[0] == 'gate': gate(a[1:] or KINDS)
    elif a[0] == 'g9': g9()
    elif a[0] == 'warp': warp()
    elif a[0] == 'run': run(a[1], a[2], a[3], a[4:])
