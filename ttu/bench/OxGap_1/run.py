"""OxGap_1 runner: the F694 light kernel (MortonOpt_1 "ind", identity index: one ray per lane, rays in OptiX's own 32 byte array) against OptiX, with the block size and ncu as variables.
    run.py gate                                      stage 0 suite per kernel (writes the stage 1 marker)
    run.py g9                                        one warp, hit ray (tri1) and miss ray (par:1024:s) against base and OptiX
    run.py time SCENE W[,W...] TAG [PROCS]           arms ox_nat and nat; W = warps per block
    run.py ncu SCENE KIND W METRICS TAG              one profiled launch; KIND ox | ours
SCENE: rung | cam1m | cam8m. Raw /dev/shm/oxg/raw (timestamped, never overwritten). `set -o pipefail`, never piped into a following stage."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'MortonOpt_1'))
import opt_run as O  # noqa: E402
D = '/dev/shm/oxg/data'; O.RAW = RAW = '/dev/shm/oxg/raw'
SCENES = {'rung': ('tris:' + D + '/rungholt.tris', D + '/rg_cam3x_rays.bin', D + '/rg_cam3x_ref.bin'), 'cam1m': ('soup:1000000', D + '/cam_rays.bin', None), 'cam8m': ('soup:8000000', D + '/cam_rays.bin', None)}
SCENES.update({'cam1m_rows': ('soup:1000000', D + '/cam_rows_rays.bin', None), 'cam8m_rows': ('soup:8000000', D + '/cam_rows_rays.bin', None), 'rung_tile': ('tris:' + D + '/rungholt.tris', D + '/rg_tile_rays.bin', D + '/rg_tile_ref.bin')})
O.SCENES = {'soup': ('soup:100000', D + '/rnd_rays.bin', None)}   # only used by opt_run.named() for the 32 ray gate and warp inputs


def one(scene, label, env_extra, tail=()):
    sc, rays, ref = SCENES[scene]; out = '%s/%s_%s.json' % (RAW, label, O.stamp()); mo = '%s/%s_%s.jsonl' % (RAW, label, O.stamp())
    env = dict(O.ENV, MOPT_KIND=KIND, MOPT_OUT=mo, MOPT_RAYS=rays, **env_extra)
    if ref: env['MOPT_REF'] = ref
    p = subprocess.run([sys.executable, O.WRAP, O.B + '/%s_s1' % KIND, 'file:' + O.named()['soup32'], 'zero', out, '--scene', sc] + O.SETUP + list(tail), env=env, capture_output=True, text=True, timeout=120)
    print(label, ' | '.join(x for x in p.stdout.splitlines() if x.startswith('MOPT') or x.startswith('exit ')), flush=True)
    if p.returncode: sys.exit('STOP %s: exit %d\n%s\n%s' % (label, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    L = [json.loads(x) for x in open(mo)]
    for x in L:
        if x.get('wrong') or x.get('unfinished') or x.get('differ'): sys.exit('STOP wrong rays: %s' % x)
    return L


KIND = os.environ.get('OXGAP_KIND', 'ind')


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True); a = sys.argv[1:]
    if a[0] == 'gate': O.gate(a[1:] or O.KINDS)
    elif a[0] == 'g9': O.g9()
    elif a[0] == 'g9c':   # one warp, hit and miss ray, build KIND against base and OptiX
        n = O.named()
        for r, sc in (('hit', 'tri1'), ('par', 'par:1024:s')):
            got = {}
            for kind in ('base', KIND):
                got[kind] = O.one(kind, n[r], sc, 'g9c_%s_%s' % (kind, r), {'MOPT_ARMS': 'words', 'MOPT_RAYS': n[r]})
            A, B = got['base'], got[KIND]
            diff = sum(x['words'] != y['words'] for x, y in zip(A, B))
            wrong = sum(y['words'][0] != y['optix'][0] or (y['optix'][0] and (y['words'][1] & 0x1fffffff, y['words'][2] & 0x7fffffff) != (y['optix'][1], y['optix'][2])) for y in B)
            print('G9 %s %s: lanes differing from base %d of 32, wrong against OptiX %d' % (r, KIND, diff, wrong), flush=True)
            if diff or wrong: sys.exit('STOP G9 differs')
    elif a[0] == 'time':
        scene, ws, tag = a[1], [int(w) for w in a[2].split(',')], a[3]
        for p in range(int(a[4]) if len(a) > 4 else 3):
            for w in (ws if p % 2 == 0 else ws[::-1]):
                one(scene, 'time_%s_%s_w%d_p%d' % (tag, scene, w, p), {'MOPT_ARMS': 'ox_nat nat' if p % 2 == 0 else 'nat ox_nat', 'MOPT_W': str(w), 'MOPT_REPS': '10'})
    elif a[0] == 'ncu':
        scene, kind, w, metrics, tag = a[1:6]; csv = '%s/ncu_%s_%s_%s_%s.csv' % (RAW, tag, scene, kind, O.stamp())
        tail = ['--ncu', metrics, '--ncu-out', csv] + (['--ncu-kernel', 'optixLaunch'] if kind == 'ox' else [])
        one(scene, 'ncurun_%s_%s_%s' % (tag, scene, kind), {'MOPT_ARMS': 'ox_nat' if kind == 'ox' else 'nat', 'MOPT_W': w, 'MOPT_REPS': '0'}, tail)
        print(csv)
