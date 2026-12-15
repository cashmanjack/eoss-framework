"""Phase D runner for the RTX 2060 (Cashman-laptop, SM75): one timed case at a time through ttu/harness/setup3/run.py, with the logging this laptop needs.

    phaseD_run.py OUTDIR CASES.json        CASES.json: [{"name": ..., "build": BIN, "rays": "hit", "args": [...], "kind": "hit"|"miss"|"any", "witness": 200, "settle": 500}, ...]
    (env: TTU_GPU, LAPTOP_TTU_APPROVED as for run.py; the runner sets neither)

Per case:
  1. refuse if any compute process is on the GPU (nvidia-smi PIDs, never process names);
  2. wait until the GPU is at or below COOL_C (default 65 C; at most 900 s), logging the wait;
  3. nvidia-smi sampler (our own Popen, every 50 ms: time, SM and memory clock, power, temperature, pstate, clock event reasons) to OUTDIR/NAME_TS_smi.csv;
  4. run.py BIN RAYS zero OUTDIR/NAME_TS.json ARGS --clkwit US --settle MS (run.py keeps every gate: check_seq marker, stage gate, approval, timeout 30);
  5. stop the sampler (by its PID), parse the raw json: every lane's result against OptiX's reference (bit exact: hit, t, u, v, face), the result the same in
     every launch, per launch: session cycles (clock64), session ns (globaltimer, --gtime builds), witness clock (clock64 / globaltimer over US microseconds right
     after the launch), flags 'preempted' (session globaltimer span longer than its cycles at the witness clock by more than 2 us: a display time slice, F906)
     and 'clock_moved' (witness clock more than 2 percent from the case median);
  6. OUTDIR/NAME_TS_summary.json with all of that, the NVML statistics over the case window, the build sha256, driver, arguments.
Raw files are opened with mode x (never overwritten). The first failure of any kind stops the runner (exit 1); nothing is retried.
"""
import hashlib, json, os, statistics as st, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
RUN = os.path.join(ROOT, 'ttu', 'harness', 'setup3', 'run.py')
COOL_C = int(os.environ.get('PHASED_COOL_C', '65'))
SMI_Q = 'timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate,clocks_event_reasons.active'
f32 = lambda u: struct.unpack('<f', struct.pack('<I', u & 0xffffffff))[0]


def smi(*a):
    return subprocess.run(['nvidia-smi'] + list(a), capture_output=True, text=True).stdout.strip()


def gpu():
    return os.environ.get('TTU_GPU', '0')


def compute_pids():
    return [x for x in smi('-i', gpu(), '--query-compute-apps=pid', '--format=csv,noheader').split() if x]


def temp():
    return int(smi('-i', gpu(), '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'))


def cooldown(log):
    t0 = time.time(); t = temp()
    while t > COOL_C:
        if time.time() - t0 > 900: sys.exit('STOP: GPU still at %d C after 900 s' % t)
        time.sleep(2); t = temp()
    log['cool_wait_s'] = round(time.time() - t0, 1); log['temp_start_c'] = t


def nvml_stats(csv):
    rows = [l.split(', ') for l in open(csv) if l.strip()]
    num = lambda x: float(x.split()[0]) if x.split()[0].replace('.', '', 1).isdigit() else None
    clk = [num(r[1]) for r in rows if len(r) >= 7]; pw = [num(r[3]) for r in rows if len(r) >= 7]; tp = [num(r[4]) for r in rows if len(r) >= 7]
    clk = [c for c in clk if c is not None]; pw = [p for p in pw if p is not None]; tp = [x for x in tp if x is not None]
    return {'samples': len(rows), 'sm_mhz_min': min(clk, default=None), 'sm_mhz_med': st.median(clk) if clk else None, 'sm_mhz_max': max(clk, default=None),
            'power_w_max': max(pw, default=None), 'temp_c_max': max(tp, default=None), 'pstates': sorted({r[5] for r in rows if len(r) >= 7}),
            'reasons': sorted({r[6].strip() for r in rows if len(r) >= 7})}


def check_results(j, kind):
    """Every lane of the last launch's output (SM75 IAS slots) against OptiX's reference for that lane: (lanes checked, list of problems)."""
    bad = []; out = j.get('out') or []; ref = j.get('ref') or []
    for i, o in enumerate(out):
        r = ref[i] if i < len(ref) else ref[0]
        hit = o[3]
        if r['hit'] == 0:
            ok = hit == 0 and all((o[k] & 0xffffffff) == 0xffffffff for k in (24, 25, 40, 41))
        else:
            ok = (hit == 1 and (o[41] & 0x7fffffff) == int(r['t'], 16) and o[41] >> 31 == 1 and (o[24] & 0x7fffffff) == int(r['u'], 16)
                  and (o[25] & 0xffffffff) == int(r['v'], 16) and (o[24] >> 31) == (1 - r['front']) and (o[40] & 0x1fffffff) == r['prim'])
        if kind == 'hit' and r['hit'] != 1: ok = False
        if kind == 'miss' and r['hit'] != 0: ok = False
        if not ok: bad.append((i, r, [o[k] for k in (3, 24, 25, 40, 41)]))
    return len(out), bad


def per_launch(j):
    L = j.get('launches') or []
    rows = []
    for k, l in enumerate(L):
        pb = (l.get('per_block') or [{}])[0]
        clk = pb.get('warp_clk') or l.get('warp_clk') or []
        gt = pb.get('gt') or []
        w = l.get('wit')
        ghz = (w[0] / w[1]) if w and w[1] else None
        cyc = [e - s for s, e in clk]
        gns = [e - s for s, e in gt] if gt and any(e for _, e in gt) else []
        rows.append({'launch': k, 'same_as_first': l.get('same_as_first'), 'ms': l.get('ms'), 'cyc': cyc, 'gt_ns': gns, 'wit': w, 'wit_ghz': ghz})
    g = [r['wit_ghz'] for r in rows if r['wit_ghz']]
    med = st.median(g) if g else None
    for r in rows:
        r['clock_moved'] = bool(med and r['wit_ghz'] and abs(r['wit_ghz'] / med - 1) > 0.02)
        r['preempted'] = bool(r['gt_ns'] and r['wit_ghz'] and any(ns - c / r['wit_ghz'] > 2000 for c, ns in zip(r['cyc'], r['gt_ns'])))
    return rows, med


def run_case(outdir, c):
    ts = time.strftime('%Y%m%dT%H%M%S')
    base = os.path.join(outdir, '%s_%s' % (c['name'], ts))
    log = {'name': c['name'], 'ts': ts, 'build': c['build'], 'build_sha256': hashlib.sha256(open(c['build'], 'rb').read()).hexdigest(),
           'layout': json.load(open(c['build'] + '.layout.json')), 'rays': c['rays'], 'args': c.get('args', []), 'kind': c.get('kind', 'any'),
           'driver': open('/sys/module/nvidia/version').read().strip(), 'host': os.uname().nodename, 'gpu': gpu(), 'cool_c': COOL_C,
           'clocks_applied': smi('-i', gpu(), '--query-gpu=clocks.max.sm,clocks.applications.graphics,power.limit', '--format=csv,noheader')}
    p = compute_pids()
    if p: sys.exit('STOP: compute processes on GPU %s: %s' % (gpu(), p))
    cooldown(log)
    wit, settle = int(c.get('witness', 200)), int(c.get('settle', 500))
    cmd = [sys.executable, RUN, c['build'], c['rays'], 'zero', base + '.json'] + list(c.get('args', [])) + (['--clkwit', str(wit)] if wit else []) + (['--settle', str(settle)] if settle else [])
    log['cmd'] = cmd
    with open(base + '_smi.csv', 'x') as sf:
        sp = subprocess.Popen(['nvidia-smi', '-i', gpu(), '--query-gpu=' + SMI_Q, '--format=csv,noheader', '-lms', '50'], stdout=sf, stderr=subprocess.DEVNULL)
        try:
            time.sleep(0.2)
            r = subprocess.run(cmd, capture_output=True, text=True)
            time.sleep(0.2)
        finally:
            sp.terminate(); sp.wait(timeout=5)
    with open(base + '_stdout.txt', 'x') as f: f.write(r.stdout + '\n--- stderr\n' + r.stderr)
    log['exit'] = r.returncode; log['nvml'] = nvml_stats(base + '_smi.csv')
    ok = r.returncode == 0 and 'ttu_one: no error' in r.stdout and os.path.exists(base + '.json')
    if ok:
        j = json.load(open(base + '.json'))
        log['ttu_status'] = j.get('ttu_status'); log['repeat'] = len(j.get('launches') or []); log['warps'] = j.get('warps'); log['blocks'] = j.get('blocks')
        stage = log['layout'].get('stage')
        if stage == 1:
            n, bad = check_results(j, log['kind']); log['lanes_checked'] = n; log['wrong_lanes'] = bad[:8]; log['n_wrong'] = len(bad)
            ok = ok and n > 0 and not bad and all(l.get('same_as_first', True) for l in j.get('launches') or [])
        rows, med = per_launch(j); log['launches'] = rows; log['wit_ghz_median'] = med
        log['n_preempted'] = sum(x['preempted'] for x in rows); log['n_clock_moved'] = sum(x['clock_moved'] for x in rows)
        ok = ok and log['ttu_status'] == 'no error'
    log['ok'] = bool(ok)
    with open(base + '_summary.json', 'x') as f: json.dump(log, f, indent=1)
    print('%-28s %s exit %d nvml %s..%s MHz max %s W %s C | wit %s GHz | preempted %s clock_moved %s %s' % (
        c['name'], 'OK' if ok else 'FAILED', r.returncode, log['nvml']['sm_mhz_min'], log['nvml']['sm_mhz_max'], log['nvml']['power_w_max'], log['nvml']['temp_c_max'],
        '%.4f' % log['wit_ghz_median'] if log.get('wit_ghz_median') else '-', log.get('n_preempted'), log.get('n_clock_moved'),
        ('wrong lanes %d' % log['n_wrong']) if log.get('n_wrong') else ''), flush=True)
    if not ok: sys.exit('STOP at %s (see %s_stdout.txt and _summary.json)' % (c['name'], base))
    return log


if __name__ == '__main__':
    outdir, cases = sys.argv[1], json.load(open(sys.argv[2]))
    os.makedirs(outdir, exist_ok=True)
    for c in cases: run_case(outdir, c)
