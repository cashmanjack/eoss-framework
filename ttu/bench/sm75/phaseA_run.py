"""Phase A on the RTX 2060 Mobile (SM75): plain CUDA chase and Cache_1/Cache_2 (no TTU). Predictions: model/predictions_2060_cache.md.

    ~/.venvs/eoss/bin/python ttu/bench/sm75/phaseA_run.py WORK [chase] [cache]

Binaries /dev/shm/t75/chase and /dev/shm/t75/cache1 (nvcc -arch=sm_75). Every case: compute process list empty (nvidia-smi, PIDs) before it,
timeout -k 2 60 (cache modes 600), an nvidia-smi sampler (SM clock, memory clock, power, temperature, throttle reasons, 50 ms) started and
stopped by its own handle around the case, raw files with a timestamp in the name opened with mode x (never overwritten). Cooldown: wait
until the GPU is under COOL_C before each case. Writes WORK/phaseA_<ts>.csv and .json (derived, with clock statistics per case)."""
import csv, json, os, statistics, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'config'))
import gpucfg

FLUSH_MB, COOL_C = 32, 65
CHASE = [(16, 'ca'), (32, 'ca'), (48, 'ca'), (64, 'ca'), (96, 'ca'), (16, 'cg'), (16, 'cross'), (64, 'cross'),
         (256, 'ca'), (512, 'ca'), (1024, 'ca'), (1536, 'ca'), (2048, 'ca'), (2304, 'ca'), (2560, 'ca'), (2816, 'ca'), (3072, 'ca'),
         (3328, 'ca'), (3584, 'ca'), (4096, 'ca'), (5120, 'ca'), (6144, 'ca'), (8192, 'ca'), (16384, 'ca'), (65536, 'ca'),
         (64, 'cold'), (1024, 'cold')]
CACHE = [('l1sect',), ('l1cap',), ('l1assoc',), ('l2assoc',), ('l2lat', '99', '16384')]
SMI_Q = 'timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active'


def gpu_free(idx):
    comp, gfx = gpucfg.users(idx)
    if comp: sys.exit('STOP: compute processes on GPU %d: %s' % (idx, comp))
    return gfx


def temp(idx):
    return int(subprocess.run(['nvidia-smi', '-i', str(idx), '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip())


def cool(idx):
    t0 = time.time()
    while temp(idx) > COOL_C and time.time() - t0 < 300: time.sleep(5)
    time.sleep(2)


def sampled(idx, cmd, smi_path, env, tmo):
    """Run cmd with an nvidia-smi sampler alive around it; the sampler is stopped through its own Popen handle."""
    with open(smi_path, 'x') as f:
        smi = subprocess.Popen(['nvidia-smi', '-i', str(idx), '--query-gpu=' + SMI_Q, '--format=csv,noheader,nounits', '-lms', '50'], stdout=f, stderr=subprocess.DEVNULL)
        time.sleep(0.3)
        try:
            p = subprocess.run(['timeout', '-k', '2', str(tmo)] + cmd, capture_output=True, text=True, env=env)
        finally:
            time.sleep(0.2); smi.terminate(); smi.wait(5)
    return p


def clockstats(smi_path):
    rows = []
    for ln in open(smi_path):
        t = [x.strip() for x in ln.split(',')]
        try: rows.append((float(t[1]), float(t[2]), float(t[3]), float(t[4]), t[5]))
        except (ValueError, IndexError): pass
    if not rows: return {}
    sm = [r[0] for r in rows]; pw = [r[2] for r in rows]; tc = [r[3] for r in rows]
    return dict(n=len(rows), sm_mhz_min=min(sm), sm_mhz_med=statistics.median(sm), sm_mhz_max=max(sm), mem_mhz_med=statistics.median(r[1] for r in rows),
                power_w_max=max(pw), temp_c_max=max(tc), throttle_reasons=sorted(set(r[4] for r in rows)))


def main():
    work = sys.argv[1]; steps = sys.argv[2:] or ['chase', 'cache']; os.makedirs(work, exist_ok=True)
    cfg = gpucfg.load(int(os.environ.get('TTU_GPU', '0'))); idx = cfg.index
    env = dict(cfg.env(), CHASE_FLUSH_MB=str(FLUSH_MB))
    ts = time.strftime('%Y%m%dT%H%M%S'); rows = []
    meta = dict(ts=ts, gpu=cfg.name, sm=cfg.sm, sms=cfg.sm_count, l2_bytes=cfg.l2_bytes, driver=cfg.driver, flush_mb=FLUSH_MB, cool_c=COOL_C, cases=[])
    if 'chase' in steps:
        for kb, mode in CHASE:
            gfx = gpu_free(idx); cool(idx)
            out = '%s/chase_%s_%d_%s.json' % (work, mode, kb, ts); smi = out[:-5] + '_smi.csv'
            if os.path.exists(out): sys.exit('refusing to overwrite ' + out)
            p = sampled(idx, ['/dev/shm/t75/chase', str(kb), mode, out], smi, env, 60)
            if p.returncode: sys.exit('STOP: chase %d %s exit %d %s' % (kb, mode, p.returncode, p.stderr[-300:]))
            c = json.load(open(out))['cycles_per_load'][1:]; cs = clockstats(smi)
            r = dict(test='chase', size_kb=kb, mode=mode, cyc_med=statistics.median(c), cyc_min=min(c), cyc_max=max(c), raw=os.path.basename(out), gfx_clients=len(gfx), **cs)
            rows.append(r); meta['cases'].append(r)
            print('chase %6d KB %-5s %7.1f cyc/load  SM %s-%s MHz  %s W  %s C' % (kb, mode, r['cyc_med'], cs.get('sm_mhz_min'), cs.get('sm_mhz_max'), cs.get('power_w_max'), cs.get('temp_c_max')), flush=True)
    if 'cache' in steps:
        for case in CACHE:
            gfx = gpu_free(idx); cool(idx)
            out = '%s/cache1_%s_%s.txt' % (work, case[0], ts); smi = out[:-4] + '_smi.csv'
            p = sampled(idx, ['/dev/shm/t75/cache1'] + list(case), smi, env, 600)
            with open(out, 'x') as f: f.write(p.stdout)
            if p.returncode: sys.exit('STOP: cache1 %s exit %d %s' % (case[0], p.returncode, p.stderr[-300:]))
            cs = clockstats(smi); r = dict(test='cache1', mode=' '.join(case), lines=len(p.stdout.splitlines()), raw=os.path.basename(out), gfx_clients=len(gfx), **cs)
            rows.append(r); meta['cases'].append(r)
            print('cache1 %-16s %6d lines  SM %s-%s MHz  %s W  %s C' % (r['mode'], r['lines'], cs.get('sm_mhz_min'), cs.get('sm_mhz_max'), cs.get('power_w_max'), cs.get('temp_c_max')), flush=True)
    keys = sorted({k for r in rows for k in r})
    with open('%s/phaseA_%s.csv' % (work, ts), 'x', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow(r) for r in rows]
    with open('%s/phaseA_%s.json' % (work, ts), 'x') as f: json.dump(meta, f, indent=1)
    print('done', ts)


if __name__ == '__main__':
    main()
