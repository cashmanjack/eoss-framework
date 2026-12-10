"""LocOpt_1 tasks 2 and 3 runner (build: loc_build.py). `set -o pipefail`, never piped into a following stage; stop at the first fault, hang or wrong ray.
    loc_run.py gate KIND...                 stage 0 suite per kernel (writes the stage 1 marker)
    loc_run.py g9 KIND...                   one warp, hit ray (tri1) and miss ray (par:1024:s), then 1 warp of soup rays, all against OptiX
    loc_run.py time SCENE TAG KIND W ARM... one process on the whole ray set (30 s limit); REPS=env LOC_REPS (default 10)
    loc_run.py ncu SCENE TAG KIND W ARM     one profiled launch of ttu_one
SCENE s8 | s32 (soup seed 99, 7,574,432 and 7,728,000 random hit rays, /dev/shm/locopt/data). Raw /dev/shm/locopt/raw (timestamped, never overwritten)."""
import json, os, struct, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'MortonOpt_1'))
import opt_run as O  # noqa: E402
import loc_build as LB  # noqa: E402
TOP = LB.TOP; B = LB.B; RAW = TOP + '/raw'; DATA = TOP + '/data'; O.RAW = RAW
SCENES = {'s8': ('soup:8000000', DATA + '/s8_rays.bin', DATA + '/s8_ref.bin'), 's32': ('soup:32000000', DATA + '/s32_rays.bin', DATA + '/s32_ref.bin'),
          's8d': ('soup:8000000', DATA + '/s8_rays.bin', DATA + '/s8_ref.bin')}
NCU = 'gpu__time_duration.sum,sm__cycles_active.avg,sm__cycles_active.max,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,lts__t_sectors.sum,dram__bytes_read.sum,dram__bytes_write.sum'
SETUP = O.SETUP


def rounds(kind): return LB.ROUNDS[kind][1] if kind in LB.ROUNDS else 1


def named(kind):
    k = rounds(kind); n = 32 * k
    pk = lambda r: struct.pack('<8f', *r) * n
    return {'hit': O.rayfile('hit_%d' % n, pk((0, 0, -1, 0, 0, 0, 1, 1e16))), 'par': O.rayfile('par_%d' % n, pk((0, 0, -2, 0, 0, 0, 1, 1e16))),
            'soup': O.rayfile('soup_%d' % n, open(SCENES['s8'][1], 'rb').read(32 * n))}


def warp_env(kind, rays):
    e = {'MOPT_ARMS': 'S:w1' if kind in LB.ROUNDS else 'words', 'MOPT_RAYS': rays, 'MOPT_W': str(LB.ROUNDS[kind][0]) if kind in LB.ROUNDS else '1', 'MOPT_REPS': '0'}
    if kind in LB.ROUNDS: e['LOC_R'] = str(rounds(kind)); e['LOC_NB'] = str(LB.BLOCKS.get(kind, 142))
    return e


def go(kind, scene_str, label, mopt, tail=()):
    out = '%s/%s_%s.json' % (RAW, label, O.stamp()); mo = '%s/%s_%s.jsonl' % (RAW, label, O.stamp())
    env = dict(O.ENV, MOPT_KIND='basec' if kind in LB.ROUNDS else kind, MOPT_OUT=mo, MOPT_SEED='99', **mopt)
    p = subprocess.run([sys.executable, O.WRAP, '%s/%s_s1' % (B, kind), 'file:' + named('indc')['soup'], 'zero', out, '--scene', scene_str] + SETUP + list(tail), env=env, capture_output=True, text=True, timeout=150)
    print(label, '| ' + ' | '.join(x for x in p.stdout.splitlines() if x.startswith('MOPT') or x.startswith('exit ')), flush=True)
    if p.returncode: sys.exit('STOP %s: exit %d\n%s\n%s' % (label, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    L = [json.loads(x) for x in open(mo)]
    for x in L:
        if x.get('differ') or (mopt['MOPT_ARMS'] != 'words' and (x.get('wrong') or x.get('unfinished'))): sys.exit('STOP wrong rays: %s' % x)
    return L


def gate(kinds):
    for kind in kinds:
        n = named(kind); s0, s1 = B + '/%s_s0' % kind, B + '/%s_s1' % kind
        cases = [(s0, ['file:' + named('indc')['soup'], 'zero', '%s/s0_%s_%s_%s.json' % (RAW, kind, r, O.stamp()), '--scene', sc] + SETUP) for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s'), ('soup', 'soup:100000'))]
        env = dict(O.ENV, MOPT_KIND='basec' if kind in LB.ROUNDS else kind, MOPT_SEED='99', MOPT_OUT='%s/s0arm_%s_%s_PID.jsonl' % (RAW, kind, O.stamp()), **warp_env(kind, n['soup']))
        k = O.stagegate.suite(s1, cases, O.WRAP, env=env)
        print('gate %s: stage 0 %d cases passed, marker for %s' % (kind, k, O.stagegate.sha(s1)[:12]), flush=True)


def g9(kinds):
    for kind in kinds:
        n = named(kind)
        for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s'), ('soup', 'soup:100000')):
            L = go(kind, sc, 'g9_%s_%s' % (kind, r), warp_env(kind, n[r]))
            if kind in LB.ROUNDS:
                x = L[-1]; bad, got = x['wrong'], L[0]['checked']
            else:
                bad = sum(y['words'][0] != y['optix'][0] or (y['optix'][0] and (y['words'][1] & 0x1fffffff, y['words'][2] & 0x7fffffff) != (y['optix'][1], y['optix'][2])) for y in L); got = len(L)
            print('G9 %s %s: %d rays checked, wrong %d' % (r, kind, got, bad), flush=True)
            if bad: sys.exit('STOP G9')


def full(scene, kind, w, arms, label, reps=None, tail=()):
    sc, rays, ref = SCENES[scene]
    e = {'MOPT_ARMS': ' '.join(arms), 'MOPT_RAYS': rays, 'MOPT_REF': ref, 'MOPT_W': str(w), 'MOPT_REPS': reps if reps is not None else os.environ.get('LOC_REPS', '10')}
    if kind in LB.ROUNDS:
        assert int(w) == LB.ROUNDS[kind][0]; e['LOC_R'] = str(rounds(kind)); e['LOC_NB'] = str(LB.BLOCKS.get(kind, 142))
    if os.environ.get('LOC_REPACK'): e['LOC_REPACK'] = os.environ['LOC_REPACK']
    return go(kind, sc, label, e, tail)


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True); a = sys.argv[1:]
    if a[0] == 'gate': gate(a[1:])
    elif a[0] == 'g9': g9(a[1:])
    elif a[0] == 'time': full(a[1], a[3], int(a[4]), a[5:], 'time_%s_%s_%s_w%s' % (a[2], a[1], a[3], a[4]))
    elif a[0] == 'ncu':
        scene, tag, kind, w, arm = a[1:6]; csv = '%s/ncu_%s_%s_%s_%s.csv' % (RAW, tag, scene, kind, O.stamp())
        full(scene, kind, int(w), [arm], 'ncurun_%s_%s_%s' % (tag, scene, kind), reps='0', tail=['--ncu', NCU, '--ncu-out', csv]); print(csv)
