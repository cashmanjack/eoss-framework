"""F727 (predictions model/predictions_inflight.md): warps in flight in the RT unit. RTX 6000 Ada GPU 1. Scene par:64:s, one identical +z miss ray per lane.
  one:    one shot, barrier start, one query per lane (L1 cold, L2 warm), per warp clocks and global timer (build --clock --sync --gtime --smfilter), W up to 32.
  steady: persistent kernel storing nothing per ray (build --slim --loop 32 --outer R --same-record --coal --hoist --lean-ld --sumonly --smfilter, 96 regs), W up to 21; throughput from back to back launches (setup3 --energy S: launches, seconds, mean SM clock).
Placements: sm (SM 0), tpc (SMs 0 and 1), two (SMs 0 and 2). Raw /dev/shm/f727/raw (timestamped, never overwritten).
    /usr/bin/python3 run.py build | gate | small | one PROCS | steady PROCS SECONDS      (set -o pipefail; never piped)"""
import json, os, struct, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S3 = os.path.join(HERE, '..', '..', 'harness', 'setup3')
sys.path.insert(0, os.path.join(HERE, '..', '..', 'config')); import stagegate  # noqa: E402
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); WRAP = os.path.join(S3, 'run.py')
TOP = '/dev/shm/f727'; B = TOP + '/b'; RAW = TOP + '/raw'; HOST = TOP + '/h/setup3'; R = 512
ENV = dict(os.environ, TTU_GPU='1', CUDA_HOME=os.path.expanduser('~/opt/cuda-12.8')); ENV.pop('CUDA_VISIBLE_DEVICES', None)
ENV['PATH'] = ENV['CUDA_HOME'] + '/bin:' + ENV['PATH']; ENV['LD_LIBRARY_PATH'] = ENV['CUDA_HOME'] + '/lib64:' + ENV.get('LD_LIBRARY_PATH', '')
BUILD = {'one': ['--clock', '--sync', '--gtime', '--smfilter', '--remap', '--compact-out', '--regs', '64', '--max-out', '61'],
         'steady': ['--slim', '--remap', '--compact-out', '--regs', '96', '--max-out', '61', '--loop', '32', '--outer', str(R), '--stride', '0', '--same-record', '--coal', '--hoist', '--lean-ld', '--sumonly', '--smfilter']}
PLACE = {'sm': ('0,0', [0]), 'tpc': ('0,1', [0, 1]), 'two': ('0,2', [0, 2])}
SCENE = os.environ.get('INFLIGHT_SCENE', 'par:64:s')
RAY = {'par:64:s': (0., 0., -2.), 'par:256:s': (0., 0., -2.), 'par:1024:s': (0., 0., -2.), 'tri1': (0., 0., -1.)}   # +z; par: miss through every box, tri1: hit
W_ONE = [1, 2, 4, 6, 8, 12, 16, 24, 32]; W_STEADY = [1, 2, 4, 6, 8, 12, 16, 20]


def stamp(): return time.strftime('%Y%m%dT%H%M%S') + '_%06d' % (time.time_ns() // 1000 % 1000000)
def bpath(k, s): return '%s/%s_s%d' % (B, k, s)


def rayfile(scene, W):
    f = '%s/ray_%s_w%d.bin' % (TOP, scene.replace(':', ''), W)
    if not os.path.exists(f):
        o = RAY[scene]; np.tile(np.array([*o, 0., 0., 0., 1., 1e16], np.float32), (32 * W, 1)).tofile(f)   # the host wants a multiple of warps x 32
    return f


def build():
    os.makedirs(B, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    for f in ('setup3_dev.ptx', 'words.txt'):
        if not os.path.exists(B + '/' + f): os.link(TOP + '/h/' + f, B + '/' + f)
    for k, flags in BUILD.items():
        for s in (0, 1):
            out = bpath(k, s)
            if os.path.exists(out): continue
            p = subprocess.run([VENV, os.path.join(S3, 'build_patch.py'), '--stage', str(s), '--bin', HOST, '--out', out] + flags, capture_output=True, text=True, env=ENV)
            if p.returncode: sys.exit(p.stdout + p.stderr)
            c = subprocess.run([VENV, os.path.join(S3, 'check_seq.py'), out], capture_output=True, text=True, env=ENV)
            if 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
            print('built', out, 'check_seq ALL PASS', flush=True)


def args(k, scene, place, W, extra):
    a = ['--scene', scene, '--warps', str(W), '--blocks', '142', '--sms', PLACE[place][0]]
    if k == 'steady': a += ['--gopaque', '--slim', '--loop', '--coal', '--quick']
    return a + extra


def cmd(k, s, scene, place, W, out, extra):
    return [bpath(k, s), 'file:' + rayfile(scene, W), 'zero', out] + args(k, scene, place, W, extra)


def launch(k, s, scene, place, W, label, extra):
    smi = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if smi.returncode or smi.stdout.strip(): sys.exit('STOP: GPU not empty: %r' % smi.stdout)
    out = '%s/%s_%s.json' % (RAW, label, stamp()); assert not os.path.exists(out)
    p = subprocess.run([sys.executable, WRAP] + cmd(k, s, scene, place, W, out, extra), capture_output=True, text=True, env=ENV, timeout=120)
    if p.returncode or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    return json.load(open(out)), p.stdout, out


def gate():
    for k in BUILD:
        cases = []
        for scene in ('tri1', SCENE):
            out = '%s/gate_%s_%s_%s.json' % (RAW, k, scene.replace(':', ''), stamp())
            c = cmd(k, 0, scene, 'sm', 1, out, ['--repeat', '2'])
            cases.append((c[0], c[1:]))
        n = stagegate.suite(bpath(k, 1), cases, WRAP, env=ENV)
        print('gate', k, 'stage 0', n, 'cases passed', flush=True)


def one_point(scene, place, W, label, reps=31):
    j, so, out = launch('one', 1, scene, place, W, label, ['--repeat', str(reps)])
    n = len(PLACE[place][1]); lat = []; thr = []; hz = []; overlap = []
    for l in j['launches'][1:]:
        pb = l['per_block']
        assert sorted(b['sm'] for b in pb) == PLACE[place][1], pb
        for b in pb:
            lat += [e - s for s, e in b['warp_clk']]
            hz += [(e - s) / (ge - gs) for (s, e), (gs, ge) in zip(b['warp_clk'], b['gt'])]   # SM cycles per ns
        a = min(g[0] for b in pb for g in b['gt']); z = max(g[1] for b in pb for g in b['gt'])
        f = sorted(hz)[len(hz) // 2]; thr.append(n * W * 32 / ((z - a) * f))
        if n == 2:
            s0, e0 = min(g[0] for g in pb[0]['gt']), max(g[1] for g in pb[0]['gt']); s1, e1 = min(g[0] for g in pb[1]['gt']), max(g[1] for g in pb[1]['gt'])
            overlap.append((min(e0, e1) - max(s0, s1)) / (max(e0, e1) - min(s0, s1)))
    # results of lane 0 of every warp that ran against the OptiX reference (all lanes carry the same ray)
    ref = j['ref'][0]; bad = 0
    for wo in j['warp_out']:
        f_ = lambda u: struct.unpack('<f', struct.pack('<I', u))[0]
        bad += wo[3] != ref['hit'] or (ref['hit'] == 1 and ((wo[44] & 0x1fffffff) != ref['prim'] or abs(-f_(wo[45]) - f_(int(ref['t'], 16))) > 1e-6))
    r = dict(kind='one', scene=scene, place=place, W=W, lat_med=float(np.median(lat)), lat_mean=float(np.mean(lat)), lat_max=float(np.percentile(lat, 99)), thr=float(np.median(thr)),
             ghz=float(np.median(hz)), overlap=float(np.median(overlap)) if overlap else None, results=len(j['warp_out']), bad=int(bad), raw=out)
    if bad or not j['warp_out']: sys.exit('STOP results differ from OptiX: %r' % r)
    return r


def steady_point(scene, place, W, label, secs):
    fin, ref = TOP + '/fin.bin', TOP + '/ref.bin'
    for f in (fin, ref):
        if os.path.exists(f): os.remove(f)
    j, so, out = launch('steady', 1, scene, place, W, label, ['--repeat', '3', '--dump-final', fin, '--dump-ref', ref] + (['--energy', str(secs)] if secs else []))
    a = np.fromfile(fin, np.uint32).reshape(-1, 14); o = np.fromfile(ref, np.uint32).reshape(-1, 8)[:1]
    ran = a[:, 0] != 0x77777777; n = len(PLACE[place][1])
    want = n * W * 32
    bad = int((a[ran, 0] != o[0, 0]).sum() + (a[ran, 13] != 0).sum())
    if o[0, 0]: bad += int(((a[ran, 3] & 0x1fffffff) != o[0, 2]).sum() + (np.abs(np.abs(a[ran, 4].view(np.float32)) - o[0, 1:2].view(np.float32)) > 1e-6).sum())
    if int(ran.sum()) != want or bad: sys.exit('STOP steady results: ran %d want %d bad %d' % (ran.sum(), want, bad))
    r = dict(kind='steady', scene=scene, place=place, W=W, R=R, results=int(ran.sum()), bad=bad, ms=j['launches'][-1]['ms'], raw=out)
    if secs:
        e = json.loads([l for l in so.splitlines() if l.startswith('ENERGY ')][0][7:])
        rays = e['launches'] * want * R
        mhz = e['sm_mhz_mean'] or e['sm_mhz_end']   # the mean is sampled every 400 launches only: 0 for long launches, then the clock at the end of the window
        r.update(launches=e['launches'], s=e['s'], mhz=mhz, mhz_from='mean' if e['sm_mhz_mean'] else 'end', rays_per_s=rays / e['s'], thr=rays / e['s'] / (mhz * 1e6))
        r['lat_little'] = want / n * n / r['thr']   # cycles: warps in flight x 32 / throughput, per warp query
    for f in (fin, ref): os.remove(f)
    return r


def small():
    for scene in ('tri1', 'par:64:s', 'par:1024:s'):   # hit, the sweep's miss, the variant rule's miss
        r = one_point(scene, 'sm', 1, 'small_one', reps=3); print(r, flush=True)
        r = steady_point(scene, 'sm', 1, 'small_steady', 0); print(r, flush=True)


def sweep(kind, procs, secs):
    ws = W_ONE if kind == 'one' else W_STEADY
    fn = '%s/%s_sweep_%s_%s.jsonl' % (RAW, kind, SCENE.replace(':', ''), stamp()); f = open(fn, 'x')
    for ps in range(procs):
        pts = [(p, W) for W in ws for p in PLACE]
        for p, W in (pts if ps % 2 == 0 else pts[::-1]):
            r = one_point(SCENE, p, W, 'one_%s_w%d' % (p, W)) if kind == 'one' else steady_point(SCENE, p, W, 'steady_%s_w%d' % (p, W), secs)
            r['proc'] = ps; f.write(json.dumps(r) + '\n'); f.flush()
            print('%s %s W%d p%d: thr %.5f rays/cycle%s' % (kind, p, W, ps, r['thr'], ', lat med %.0f mean %.0f overlap %s' % (r['lat_med'], r['lat_mean'], r['overlap']) if kind == 'one' else ', %.0f MHz' % r['mhz']), flush=True)
    print('raw', fn)


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'build': build()
    elif w == 'gate': gate()
    elif w == 'small': small()
    else: sweep(w, int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 0)
