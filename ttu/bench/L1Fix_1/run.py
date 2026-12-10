"""L1Fix_1 runner: F691 to F694 again with the L1 allocating setup loads (F732), and ray prefetch strips. Kernels and host come from MortonOpt_1 (opt_build.py).
    run.py gate KIND...              stage 0 suite per kernel (writes the stage 1 marker)
    run.py g9 KIND...                one warp, hit ray (tri1) and miss ray (par:1024:s), every round: against base and OptiX
    run.py warp KIND...              one warp, 32 S soup rays, against OptiX (the full algorithm, strips included)
    run.py time SCENE W PROC KIND:ARM[,ARM...] ...   one process per KIND (30 s limit) on the whole ray set; PROC = process number
    run.py ncu SCENE KIND W ARM METRICS TAG          one profiled launch (NCU_EXTRA passed on)
SCENE: soup | rung. Raw /dev/shm/l1fix/raw (timestamped, never overwritten). `set -o pipefail`, never piped into a following stage."""
import json, os, struct, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'MortonOpt_1'))
import opt_run as O  # noqa: E402
from opt_build import SPEC  # noqa: E402
O.RAW = RAW = '/dev/shm/l1fix/raw'


def named(S):
    """Hit, miss and soup ray files of 32 S rays (one warp, S rounds)."""
    pk = lambda r: struct.pack('<8f', *r) * (32 * S)
    return {'hit': O.rayfile('rays_hit%d' % S, pk((0, 0, -1, 0, 0, 0, 1, 1e16))), 'par': O.rayfile('rays_par%d' % S, pk((0, 0, -2, 0, 0, 0, 1, 1e16))),
            'soup': O.rayfile('rays_soup%d' % S, open(O.SCENES['soup'][1], 'rb').read(1024 * S))}


def gate(kinds):
    for kind in kinds:
        n = named(SPEC[kind][2]); s0, s1 = O.B + '/%s_s0' % kind, O.B + '/%s_s1' % kind
        cases = [(s0, ['file:' + n[r], 'zero', '%s/s0_%s_%s_%s.json' % (RAW, kind, r, O.stamp()), '--scene', sc] + O.SETUP) for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s'), ('soup', 'soup:100000'))]
        env = dict(O.ENV, MOPT_KIND=kind, MOPT_ARMS='words', MOPT_RAYS=n['soup'], MOPT_W='1', MOPT_SEED='99', MOPT_OUT='%s/s0words_%s_%s_PID.jsonl' % (RAW, kind, O.stamp()))
        k = O.stagegate.suite(s1, cases, O.WRAP, env=env)
        print('gate %s: stage 0 %d cases passed, marker for %s' % (kind, k, O.stagegate.sha(s1)[:12]), flush=True)


def g9(kinds):
    for kind in kinds:
        S = SPEC[kind][2]
        for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s')):
            b = O.one('base', named(1)[r], sc, 'g9_base_%s' % r, {'MOPT_ARMS': 'words', 'MOPT_W': '1', 'MOPT_RAYS': named(1)[r]})
            if kind == 'base': continue
            x = O.one(kind, named(S)[r], sc, 'g9_%s_%s' % (kind, r), {'MOPT_ARMS': 'words', 'MOPT_W': '1', 'MOPT_RAYS': named(S)[r]})
            seq = kind.startswith(('seq', 'st')); nw = 3 if seq else 4
            diff = sum(y['words'][:nw] != b[i % 32]['words'][:nw] for i, y in enumerate(x))
            wrong = sum(y['words'][0] != y['optix'][0] or (y['optix'][0] and (y['words'][1] & 0x1fffffff, y['words'][2] & 0x7fffffff) != (y['optix'][1], y['optix'][2])) for y in x)
            ids = bool(seq) and [y['words'][3] for y in x] != list(range(32 * S))
            print('G9 %s %s: positions differing from base %d of %d, wrong against OptiX %d, idx word bad %d; position 0 %s base %s' % (r, kind, diff, len(x), wrong, ids, x[0]['words'], b[0]['words']), flush=True)
            if diff or wrong or ids or len(x) != 32 * S: sys.exit('STOP G9 differs')


def warp(kinds):
    for kind in kinds:
        S = SPEC[kind][2]; rays = named(S)['soup']
        arms = 'ox_nat gnat gmo oxmo' if kind.startswith('base') else 'nat K:mo:16'
        O.one(kind, rays, 'soup:8000000', 'warp_%s' % kind, {'MOPT_ARMS': arms, 'MOPT_RAYS': rays, 'MOPT_W': '1', 'MOPT_REPS': '1'})


def full(scene, kind, w, arms, label, reps='5', tail=()):
    sc, rays, ref = O.SCENES[scene]
    out = '%s/%s_%s.json' % (RAW, label, O.stamp()); mo = '%s/%s_%s.jsonl' % (RAW, label, O.stamp())
    env = dict(O.ENV, MOPT_KIND=kind, MOPT_OUT=mo, MOPT_SEED='99', MOPT_ARMS=arms, MOPT_RAYS=rays, MOPT_REF=ref, MOPT_W=str(w), MOPT_REPS=reps)
    p = subprocess.run([sys.executable, O.WRAP, '%s/%s_s1' % (O.B, kind), 'file:' + named(1)['soup'], 'zero', out, '--scene', sc] + O.SETUP + list(tail), env=env, capture_output=True, text=True, timeout=120)
    print(label, ' | '.join(x for x in p.stdout.splitlines() if x.startswith('MOPT') or x.startswith('exit ')), flush=True)
    if p.returncode: sys.exit('STOP %s: exit %d\n%s\n%s' % (label, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    for x in map(json.loads, open(mo)):
        if x.get('wrong') or x.get('unfinished') or x.get('differ'): sys.exit('STOP wrong rays: %s' % x)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True); a = sys.argv[1:]
    if a[0] == 'gate': gate(a[1:])
    elif a[0] == 'g9': g9(a[1:])
    elif a[0] == 'warp': warp(a[1:])
    elif a[0] == 'time':
        scene, w, p = a[1], int(a[2]), int(a[3])
        for ka in a[4:]:
            kind, arms = ka.split(':', 1)
            full(scene, kind, w, arms.replace(',', ' '), 'time_%s_%s_w%d_p%d' % (scene, kind, w, p))
    elif a[0] == 'ncu':
        scene, kind, w, arm, metrics, tag = a[1:7]; csv = '%s/ncu_%s_%s.csv' % (RAW, tag, O.stamp())
        full(scene, kind, int(w), arm, 'ncurun_%s' % tag, reps='0', tail=['--ncu', metrics, '--ncu-out', csv]); print(csv)
