"""Energy_2 part A (predictions: model/predictions_energy2.md): clock, power and energy per ray of sustained light kernel runs on all 142 SMs, RTX 6000 Ada, GPU 1.
The light kernel (TPCFast_1 `new` build: OptiX group copy, check_seq, one 16 byte record per ray), 20 warps, R = 128 rounds, 142 blocks, scene soup:100000, three ray sets:
  rhit  random rays (make_rays) that OptiX says hit; rmiss random rays that OptiX says miss; cmiss one miss ray repeated by every lane.
The same launch runs back to back for 3 s (setup3 --energy 3: NVML total energy counter); nvidia-smi samples clock and power every 20 ms during the whole process.
Stage gate before stage 1; every ray of the last launch compared with OptiX. Stop at the first fault, hang or wrong result.

    run.py build | classify | gate | smoke | go REPS         (/usr/bin/python3, CONC6_R is set to 128 here)"""
import importlib.util, json, os, statistics as st, subprocess, sys, time
os.environ['CONC6_R'] = '128'
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('c6', os.path.join(HERE, '..', 'Conc_6', 'run.py')); C6 = importlib.util.module_from_spec(sp); sp.loader.exec_module(C6)
M, C, R, W = C6.M, C6.C, C6.R, C6.W
NB, L = 142, 32 * W
TOP = '/dev/shm/energy2'; RAW = TOP + '/raw'   # raw json to /dev/shm first (2026-12-06: a classify json was 2.2 GB and filled the home quota); copied to notes/energy2 after a size check
C6.NB = NB; M.G = NB; M.TOP = TOP; M.RAW = RAW; C6.TOP = TOP; C6.RAW = RAW
FILL = 0x77777777
SMALL = {'rhit': 1.0, 'rmiss': 0.0, 'cmiss': 0.0}
ALLSMS = ','.join(str(s) for s in range(142))


def args(sms, repeat, energy=0):
    return ['--scene', 'soup:100000', '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(NB), '--repeat', str(repeat), '--quick', '--sms', '0,0', '--sm-set', sms, '--coal', '--outer', str(R), '--gopaque'] + (['--energy', str(energy)] if energy else [])


def rf(tag): return '%s/rays_%s.bin' % (TOP, tag)


def build():
    M.build(); os.makedirs(RAW, exist_ok=True)


def classify():
    """OptiX's answer for random rays (stage 0 build, --no-ttu): keep hit rays and miss rays apart. R x 142 x 640 rays per set."""
    n = R * NB * L; hits, miss, seed, crashes = [], [], 2026, 0
    while sum(map(len, hits)) < n or sum(map(len, miss)) < n:
        C.idle(); a = C6.make_rays(n, seed=seed); seed += 1
        f, ref = '%s/cand.bin' % TOP, '%s/cand_ref.bin' % TOP
        for x in (f, ref):
            if os.path.exists(x): os.remove(x)
        a.astype('<f4').tofile(f)
        for j in os.listdir(TOP):
            if j.startswith('classify_'): os.remove(os.path.join(TOP, j))
        p = subprocess.run([C.VENV, M.WRAP, M.binp('new', 0), 'file:' + f, 'zero', '%s/classify_%s.json' % (TOP, C.stamp())] + ['--scene', 'soup:100000', '--warps', str(W), '--blockrays', '--slim', '--loop', '--blocks', str(NB), '--coal', '--outer', str(R), '--gopaque', '--no-ttu', '--dump-ref', ref, '--sms', '0,0'],
                           capture_output=True, text=True, env=C.ENV, timeout=300)
        if p.returncode in (-11, 139) and crashes < 2:   # 2026-12-06: the stage 0 host (no TTU code, OptiX reference only) segfaulted once on the 4th chunk; one retry with the next seed, logged
            crashes += 1; print('host segfault (rc %d) on a no-TTU classification run, retry %d: %s' % (p.returncode, crashes, (p.stdout + p.stderr)[-300:].replace('\n', ' | ')), flush=True); continue
        if p.returncode or 'exit 0' not in p.stdout: sys.exit('STOP classify\n' + p.stdout[-3000:] + p.stderr[-2000:])
        y = np.fromfile(ref, np.uint32).reshape(-1, 8)
        assert len(y) == n, (len(y), n)
        hits.append(a[y[:, 0] == 1]); miss.append(a[y[:, 0] == 0]); print('chunk: %d hit rays, %d miss rays (candidates %d)' % (len(hits[-1]), len(miss[-1]), n), flush=True)
    os.remove(f); os.remove(ref)
    for j in os.listdir(TOP):
        if j.startswith('classify_'): os.remove(os.path.join(TOP, j))
    H = np.concatenate(hits)[:n]; Mi = np.concatenate(miss)[:n]
    for tag, arr in (('rhit', H), ('rmiss', Mi), ('cmiss', np.tile(Mi[:1], (n, 1)))):
        with open(rf(tag), 'xb') as o: o.write(arr.astype('<f4').tobytes())


def gate():
    s0, s1 = M.binp('new', 0), M.binp('new', 1)
    cases = [(s0, ['file:' + rf(t), 'zero', '%s/s0_%s_%d_%s.json' % (RAW, t, k, C.stamp())] + args(sms, 2)) for t in SMALL for k, sms in ((1, '0'), (142, ALLSMS))]
    t = time.time(); n = M.stagegate.suite(s1, cases, M.WRAP, env=C.ENV); print('stage 0 passed, %d cases, %.0f s' % (n, time.time() - t), flush=True)


def smi(path_unused=None):
    return subprocess.Popen(['nvidia-smi', '-i', '1', '--query-gpu=clocks.sm,utilization.gpu,power.draw', '--format=csv,noheader,nounits', '-lms', '20'], stdout=subprocess.PIPE, text=True)


def idle_power(sec=4):
    s = smi(); time.sleep(sec); s.terminate(); o = s.communicate(timeout=10)[0]
    v = [float(l.split(',')[2]) for l in o.split('\n') if l.strip() and int(l.split(',')[1]) == 0]
    return st.mean(v[len(v) // 4:]) if v else None


def run(label, tag, sms, repeat, energy):
    C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); fin, ref = '%s/fin_%s.bin' % (TOP, C.stamp()), '%s/ref_%s.bin' % (TOP, C.stamp())
    s = smi()
    try:
        p = subprocess.run([C.VENV, M.WRAP, M.binp('new', 1), 'file:' + rf(tag), 'zero', out] + args(sms, repeat, energy) + ['--dump-final', fin, '--dump-ref', ref], capture_output=True, text=True, env=C.ENV, timeout=120)
    finally:
        s.terminate(); o = s.communicate(timeout=10)[0]
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    nb = len(sms.split(','))
    a = np.fromfile(fin, np.uint32).reshape(R, NB, L, 14); r = np.fromfile(ref, np.uint32).reshape(R, NB, L, 8); os.remove(fin); os.remove(ref)
    ran = sorted({C6.__dict__.get('x', None) or (s_ // 2 if s_ % 2 == 0 else 71 + s_ // 2) for s_ in map(int, sms.split(','))}); done = [b for b in range(NB) if (a[0, b, :, 13] != FILL).any()]
    if done != ran: sys.exit('STOP: blocks ran %s expected %s (%s)' % (done[:6], ran[:6], out))
    x, y = a[:, ran].reshape(-1, 14), r[:, ran].reshape(-1, 8); h = y[:, 0] == 1
    bad = int((x[:, 13] == FILL).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad or float(h.mean()) != SMALL[tag]: sys.exit('STOP: %d wrong, hit fraction %f (%s)' % (bad, h.mean(), out))
    j = json.load(open(out)); ms = [l['ms'] for l in j['launches']]
    en = [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith('ENERGY ')]
    rows = [(int(l.split(',')[0]), int(l.split(',')[1]), float(l.split(',')[2])) for l in o.split('\n') if l.strip()]
    busy = [(c, q) for c, u, q in rows if u > 0]
    return dict(tag=tag, sms=nb, rays=len(ran) * L * R, ms=st.median(ms[1:] or ms), energy=en[0] if en else None, clocks=[c for c, _ in busy], power=[q for _, q in busy], file=os.path.basename(out))


def report(res, idle):
    for x in res:
        e = x['energy']; k = len(x['clocks']); h = slice(k // 4, k - k // 20)
        rate = x['rays'] / x['ms'] / 1000
        loop_rate = e['launches'] * x['rays'] / e['s'] / 1e6
        Wl = e['mJ'] / 1000 / e['s']; eng = e['mJ'] * 1e6 / (e['launches'] * x['rays']) / 1e3   # nJ per ray... mJ*1e6 = nJ; per ray
        eng = e['mJ'] * 1e6 / (e['launches'] * x['rays'])
        net = (e['mJ'] / 1000 - idle * e['s']) * 1e9 / (e['launches'] * x['rays'])
        print('%-6s %3d SM: launch median %.0f rays/us, loop %.0f rays/us | NVML loop power %.0f W (nvidia-smi mean %.0f W, idle %.0f W) | SM clock nvidia-smi median %d (%d to %d), setup3 mean %.0f MHz | gross %.1f nJ/ray, net %.1f nJ/ray' % (
            x['tag'], x['sms'], rate, loop_rate, Wl, st.mean(x['power'][h]), idle, st.median(x['clocks'][h]), min(x['clocks'][h]), max(x['clocks'][h]), e['sm_mhz_mean'], eng, net), flush=True)


def smoke():
    for tag in SMALL:
        for sms in ('0', ALLSMS):
            x = run('smoke', tag, sms, 2, 0)
            print('smoke %-6s %3d SM: %d rays equal OptiX, hit %.1f, %.0f rays/us' % (tag, x['sms'], x['rays'], SMALL[tag], x['rays'] / x['ms'] / 1000), flush=True)


def go(reps):
    res, f = [], '%s/summary_%s.json' % (RAW, C.stamp()); idles = []
    for rep in range(int(reps)):
        for tag in SMALL:
            time.sleep(3); idle = idle_power(); idles.append(idle)
            run('warm', tag, ALLSMS, 4, 1)   # clock warm up, discarded
            x = run('go%d' % rep, tag, ALLSMS, 4, 3); x['rep'] = rep; x['idle_W'] = idle; res.append(x)
            report([x], idle)
    json.dump(res, open(f, 'x'))


if __name__ == '__main__':
    cmd = sys.argv[1]
    go(sys.argv[2]) if cmd == 'go' else {'build': build, 'classify': classify, 'gate': gate, 'smoke': smoke}[cmd]()
