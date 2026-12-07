"""F726: energy per ray of our light triangle kernel (chldR, G 142 W 16 R 14, no output fill), OptiX's launch, and the best software tracer (wide SAH tree, leaf 1, variant 3), same 1,017,856 rays.
Predictions: model/predictions_energy_light.md. RTX 6000 Ada GPU 1. Method: NVML total energy counter before and after a back to back loop of launches (sync every 20), not polled, one process per window,
S seconds each: ours = setup3 --energy S, OptiX = setup3 --optix-energy S, software = swrt energy argument. Every unit ray against OptiX in every process (STOP on any wrong ray); software up to 100 per million.
Run after: run.py build chldR 142 16 14, gate chldR 142 16 14, small chldR 16 (stage 0 gate before stage 1). set -o pipefail; never piped.
    /usr/bin/python3 energy_light.py PROCS SECONDS [SCENE RAYKIND]     (3 processes, 5 s; optional single cell for a pilot)"""
import importlib.util, json, os, subprocess, sys, time
_sp = importlib.util.spec_from_file_location('light_run', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')); L = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(L)
S = L.S; GR = (142, 16, 14); KIND = 'chldR'
os.environ['LIGHT_NOCLEAR'] = '1'; os.environ['SWRT_NOCLEAR'] = '1'; os.environ.pop('LIGHT_OXCLEAR', None)


def idle_w(n=5):
    v = []
    for _ in range(n):
        r = subprocess.run(['nvidia-smi', '-i', '1', '--query-gpu=power.draw,clocks.sm,temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True)
        v.append([float(x) for x in r.stdout.strip().split(',')]); time.sleep(0.3)
    return [sorted(c[i] for c in v)[len(v) // 2] for i in range(3)]


def win(who, sc, rk, secs):
    n = L.shape(GR, KIND); t_ = S.tag(sc)
    time.sleep(4); idle = idle_w()
    if who == 'sw':
        j = S.swrun(sc, rk, 3, 128, 3, secs, 'swenergy', 1); e = j['energy']; ev = j['ms_med']; wrong = j['bad_hit'] + j['bad_prim'] + j['bad_t']; clk = e['sm_mhz_mean']
    else:
        fin, ref = '%s/fin_e.bin' % L.TOP, '%s/ref_e.bin' % L.TOP
        for f in (fin, ref):
            if os.path.exists(f): os.remove(f)
        flag = ['--energy', str(secs)] if who == 'ours' else ['--optix-energy', str(secs)]
        out, so = L.runwrap(KIND, GR, rk, sc, 'energy_%s_%s_%s' % (who, t_, rk), ['--repeat', '6', '--optix-repeat', '6', '--dump-final', fin, '--dump-ref', ref] + flag)
        j = json.load(open(out)); c = S.compare(fin, ref, n); wrong = c['bad_hit'] + c['bad_t'] + c['bad_prim'] + c['unfinished'] + c['unstored']
        tag = 'ENERGY ' if who == 'ours' else 'OXENERGY '
        e = json.loads([l for l in so.splitlines() if l.startswith(tag)][0][len(tag):]); clk = e['sm_mhz_mean']
        ev = S.med([l['ms'] for l in j['launches']][1:]) if who == 'ours' else S.med(j['optix_ms'])
        os.remove(fin); os.remove(ref)
        if wrong: sys.exit('STOP %s differs from OptiX on %d rays' % (who, wrong))
    W = e['mJ'] / 1e3 / e['s']; loop_ms = e['s'] / e['launches'] * 1e3
    return dict(who=who, scene=sc, raykind=rk, rays=n, window_s=e['s'], launches=e['launches'], loop_ms=loop_ms, event_ms=ev, W=W, sm_mhz=clk, nJ_per_ray=e['mJ'] * 1e6 / (e['launches'] * n),
                idle_W=idle[0], idle_mhz=idle[1], idle_C=idle[2], wrong=wrong)


if __name__ == '__main__':
    procs, secs = int(sys.argv[1]), float(sys.argv[2])
    cells = [(sc, k) for sc in S.SCENES for k in ('rnd', 'cam')]
    if len(sys.argv) > 4: cells = [(sys.argv[3], sys.argv[4])]
    os.makedirs(L.RAW, exist_ok=True)
    fn = '%s/energy_light_%s.jsonl' % (L.RAW, S.stamp()); f = open(fn, 'x')
    base = ['ours', 'ox', 'sw']
    for ps in range(1, procs + 1):
        order = base[(ps - 1) % 3:] + base[:(ps - 1) % 3]
        for sc, k in (cells if ps % 2 else cells[::-1]):
            for who in order:
                r = win(who, sc, k, secs); r['proc'] = ps; f.write(json.dumps(r) + '\n'); f.flush()
                print('proc %d %s %s %s: loop %.4f ms (event %.4f) %.0f W %.0f MHz %.1f nJ/ray (idle %.0f W, wrong %d)' % (ps, sc, k, who, r['loop_ms'], r['event_ms'], r['W'], r['sm_mhz'], r['nJ_per_ray'], r['idle_W'], r['wrong']), flush=True)
    print('raw', fn)
