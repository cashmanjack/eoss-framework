"""Sustained TPC sibling rates (predictions: model/predictions_sus1.md). Persistent loop kernel (build_patch --slim --remap --loop --outer --smfilter, the OptiX group copy, check_seq),
each lane traces R rays one after another; 72 blocks, only the blocks on the chosen SMs run (block 0 = SM 0, block 71 = SM 1, block 1 = SM 2). Rate = rays / launch time (CUDA events).
Every ray of every running block is compared with OptiX. GPU 1.

    run.py build | s0 | first
    run.py go NAME ARMS...        ARMS = burstcheck | rates | cause
    run.py report FILE..."""
import csv, glob, io, json, os, statistics as st, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare'))
import common as C  # noqa: E402
from t9 import rows  # noqa: E402

TOP = '/dev/shm/sus1'; RAW = os.path.join(C.ROOT, 'notes', 'sus1'); S3 = C.S3
G, W, K = 72, 20, 32
BLOCK_OF_SM = {0: 0, 1: 71, 2: 1}
M = 'l1tex__t_sectors,l1tex__t_sectors_pipe_lsu,l1tex__t_sectors_lookup_hit,l1tex__t_sectors_pipe_lsu_lookup_hit,profiler__replayer_passes'
SOUP, TWIN, PAR = 'soup:200000', 'twin:200000', 'par:256:s'


def rounds(scene):
    return 64      # (R = 4 gave a 0.23 ms launch on par:256:s: too short)


def build():
    os.makedirs(TOP + '/h', exist_ok=True); os.makedirs(TOP + '/b', exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', TOP + '/h/setup3', S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', TOP + '/b/setup3_dev.ptx', S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    sys.path.insert(0, os.path.join(HERE, '..', 'Trav_sem'))
    import importlib.util
    sp = importlib.util.spec_from_file_location('tsem', os.path.join(HERE, '..', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
    open(TOP + '/b/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for w in (20, 10):
        for R in (4, 64):
            for stage in (0, 1):
                out = binp(stage, w, R)
                p = subprocess.run([C.VENV, S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/h/setup3', '--slim', '--remap', '--compact-out', '--regs', '72', '--max-out', '61',
                                    '--loop', str(K), '--outer', str(R), '--stride', str(G * 32 * w * 96), '--smfilter', '--out', out], capture_output=True, text=True, env=C.ENV)
                if p.returncode: sys.exit(p.stdout[-2000:] + p.stderr[-2000:])
                c = subprocess.run([C.VENV, S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
                if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
                print(os.path.basename(out), 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16])


def binp(stage, w, R):
    return '%s/b/loop_w%d_R%d_s%d' % (TOP, w, R, stage)


def base_rays(s, n, seed=777):
    """s = 0: identical; s = 1: independent uniform origin and target (the Coh_1 generator)."""
    g = np.random.default_rng(seed)
    o0, t0 = np.array([0.13, -0.21, -1.4]), np.array([-0.07, 0.11, 0.2])
    U, V = g.uniform(-1, 1, (n, 3)), g.uniform(-1, 1, (n, 3))
    o = o0 * (1 - s) + s * U; t = t0 * (1 - s) + s * V
    d = t - o; d /= np.linalg.norm(d, axis=1)[:, None]
    return np.column_stack([o, np.zeros(n), d, np.full(n, 1e16)]).astype('<f4')


def rayfile(scene, s, w, mode):
    """[R rounds][72 blocks][32 w lanes]. Every block gets the same rays (rotated by 7 warps per block) unless mode: 'rays' = the block on SM 1 gets a different random set (same structure),
    'copy' = the block on SM 1 gets the same rays shifted by +16 in x (the other, identical subtree of the twin scene)."""
    R, L = rounds(scene), 32 * w
    f = '%s/rays_%s_%g_w%d_%s.bin' % (TOP, scene.replace(':', ''), s, w, mode)
    if os.path.exists(f): return f
    if scene == PAR:
        base = np.tile(np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4'), (R * L, 1))
        other = base
    else:
        base = base_rays(s, R * L)
        other = base_rays(s, R * L, seed=4242)
    with open(f, 'xb') as out:
        for r in range(R):
            for b in range(G):
                a = base[r * L:(r + 1) * L]
                if b == 71 and mode == 'rays': a = other[r * L:(r + 1) * L]
                a = np.roll(a, -32 * 7 * b, axis=0)
                if b == 71 and mode == 'copy':
                    a = a.copy(); a[:, 0] += 16
                out.write(a.tobytes())
    return f


def run(tag, scene, s, sms, w=W, mode='same', stage=1, ncu=False, repeat=4):
    C.idle()
    R = rounds(scene)
    out = '%s/%s_%s.json' % (RAW, tag, C.stamp())
    fin, ref = TOP + '/fin.bin', TOP + '/ref.bin'
    for f in (fin, ref):
        if os.path.exists(f): os.remove(f)
    ex = ['--scene', scene, '--warps', str(w), '--blockrays', '--slim', '--loop', '--blocks', str(G), '--outer', str(R), '--repeat', str(repeat), '--quick', '--sms', sms]
    if scene != PAR: ex.append('--gopaque')
    if stage: ex += ['--dump-final', fin, '--dump-ref', ref]
    if ncu: ex += ['--ncu', M, '--ncu-out', out[:-5] + '.csv', '--ncu-skip', '1']
    p = subprocess.run([C.VENV, S3 + '/run.py', binp(stage, w, R), 'file:' + rayfile(scene, s, w, mode), 'zero', out] + ex, capture_output=True, text=True, env=C.ENV, timeout=90)
    ok = p.returncode == 0 and 'exit 0' in p.stdout and ('no error' in p.stdout or ncu)
    if not ok: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(out))
    res = dict(scene=scene, s=s, sms=sms, w=w, mode=mode, file=out)
    ran = sorted({BLOCK_OF_SM[int(x)] for x in sms.split(',')})
    res['rays'] = len(ran) * 32 * w * R
    if stage:
        a = np.fromfile(fin, np.uint32).reshape(-1, 14).reshape(R, G, 32 * w, 14)
        r = np.fromfile(ref, np.uint32).reshape(R, G, 32 * w, 8)
        done = [b for b in range(G) if (a[0, b, :, 13] != 0x77777777).any()]
        if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done, ran, out))
        x, y = a[:, ran].reshape(-1, 14), r[:, ran].reshape(-1, 8)
        hit, rh = x[:, 0] & 1, y[:, 0]
        h = rh == 1
        bad = int((x[:, 13] == 0x77777777).sum()) + int((hit[h] != 1).sum()) + int((x[~h, 0] & 1).sum() if (~h).any() else 0)
        if scene != PAR:
            bad += int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
        if bad: sys.exit('STOP: %d wrong or unstored rays (%s)' % (bad, out))
        res['hit'] = float(h.mean())
        res['ms'] = None
        res['launch_ms'] = [l['ms'] for l in j['launches']]
        res['ms'] = st.median(res['launch_ms'][1:] or res['launch_ms'])
        os.remove(fin); os.remove(ref)
    if ncu:
        t = open(out[:-5] + '.csv').read(); rr = list(csv.reader(io.StringIO(t[t.index('"ID"'):])))
        head = rr[0]
        v = [{h: float(z.replace(',', '')) for h, z in zip(head, row) if h.startswith(('l1tex__', 'profiler__'))} for row in rr[2:] if row and row[0].isdigit()]
        assert v and v[-1]['profiler__replayer_passes'] == 1
        res['counts'] = v[-1]
    return res


# (label, sms, warps, mode)
PLACES = [('solo', '0,0'), ('sib', '0,1'), ('other', '0,2')]


def go(name, arms):
    out = []
    reps = 3
    for arm in arms:
        if arm == 'rates':
            cases = [(PAR, 0.0)] + [(SOUP, s) for s in (0.0, 0.02, 0.1, 0.4, 1.0)]
            for rep in range(reps):
                for scene, s in cases:
                    for where, sms in PLACES:
                        out.append(dict(run('%s_rate_%s_%g_%s_r%d' % (name, scene.replace(':', ''), s, where, rep), scene, s, sms), arm='rates', where=where, rep=rep))
                    print('rates', rep, scene, s, 'ok', flush=True)
        else:
            for s in (0.1, 1.0):
                cases = [('solo20', '0,0', 20, 'same'), ('solo10', '0,0', 10, 'same'), ('sib20', '0,1', 20, 'same'), ('sib20rays', '0,1', 20, 'rays'), ('sib20copy', '0,1', 20, 'copy'),
                         ('sib10', '0,1', 10, 'same'), ('other20', '0,2', 20, 'same'), ('solo20B', '1,1', 20, 'rays'), ('solo20C', '1,1', 20, 'copy')]
                for rep in range(reps):
                    for label, sms, w, mode in cases:
                        out.append(dict(run('%s_cause_%g_%s_r%d' % (name, s, label, rep), TWIN, s, sms, w, mode), arm='cause', where=label, rep=rep))
                    print('cause', rep, s, 'ok', flush=True)
                for label, sms, w, mode in cases:
                    out.append(dict(run('%s_ncu_%g_%s' % (name, s, label), TWIN, s, sms, w, mode, ncu=True, repeat=2), arm='ncu', where=label, rep=0))
                print('ncu', s, 'ok', flush=True)
    f = '%s/%s_summary_%s.json' % (RAW, name, C.stamp())
    json.dump(out, open(f, 'x'))
    report([f])


def report(files):
    R = [x for f in files for x in json.load(open(f))]
    med = st.median
    cases = []
    for x in R:
        k = (x['arm'], x['scene'], x['s'])
        if k not in cases: cases.append(k)
    for arm, scene, s in cases:
        rr = [x for x in R if (x['arm'], x['scene'], x['s']) == (arm, scene, s)]
        wh = []
        for x in rr:
            if x['where'] not in wh: wh.append(x['where'])
        if arm == 'ncu':
            print('ncu %s s=%g' % (scene, s))
            for w in wh:
                x = [y for y in rr if y['where'] == w][0]; c = x['counts']
                unit = c['l1tex__t_sectors.sum'] - c['l1tex__t_sectors_pipe_lsu.sum']; hits = c['l1tex__t_sectors_lookup_hit.sum'] - c['l1tex__t_sectors_pipe_lsu_lookup_hit.sum']
                print('   %-10s unit L1 sectors per ray %7.2f, hit rate %.3f' % (w, unit / x['rays'], hits / unit))
            continue
        base = 'solo' if arm == 'rates' else 'solo20'
        def rate(w): return med([y['rays'] / y['ms'] / 1000 for y in rr if y['where'] == w])
        print('%s %s s=%g (hit %.2f): rays per microsecond; units of one SM (%s)' % (arm, scene, s, rr[0]['hit'], base))
        for w in wh:
            v = [y['rays'] / y['ms'] / 1000 / rate(base) for y in rr if y['where'] == w]
            print('   %-10s %8.1f  %.2f (%.2f to %.2f), launch %.2f ms' % (w, rate(w), med(v), min(v), max(v), med([y['ms'] for y in rr if y['where'] == w])))


if __name__ == '__main__':
    cmd = sys.argv[1]
    os.makedirs(RAW, exist_ok=True)
    if cmd == 'build':
        build()
    elif cmd == 's0':
        for w in (20, 10):
            run('s0_par_w%d' % w, PAR, 0.0, '0,1', w, stage=0, repeat=2)
            run('s0_twin_w%d' % w, TWIN, 1.0, '0,1', w, mode='copy', stage=0, repeat=2)
        print('stage 0 ok')
    elif cmd == 'first':
        for scene, s in ((PAR, 0.0), (SOUP, 0.0), (SOUP, 1.0)):
            r = run('first_%s_%g' % (scene.replace(':', ''), s), scene, s, '0,0', repeat=1)
            print(scene, s, 'ok: hit %.2f, %.2f ms' % (r['hit'], r['ms']), flush=True)
        r = run('first_twin_copy', TWIN, 1.0, '0,1', 10, mode='copy', repeat=1); print('twin copy ok: hit %.2f, %.2f ms' % (r['hit'], r['ms']))
    elif cmd == 'go':
        go(sys.argv[2], sys.argv[3:])
    else:
        report(sys.argv[2:])
