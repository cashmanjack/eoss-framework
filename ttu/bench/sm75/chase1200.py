"""Plain pointer chase at locked clocks with a clock witness per launch (2026-12-15, Cashman-laptop; no TTU).

    ~/.venvs/eoss/bin/python ttu/bench/sm75/chase1200.py WORK        binary /dev/shm/t75/pl/chase (ttu/bench/mem_latency/chase.cu, sm_75)

The Phase A case list, 21 launches per case (the first is dropped), cooled to 65 C first, nvidia-smi sampled around each case. Per launch: witness GHz, gap flag
(globaltimer span of the timed loads differs from cycles / witness by more than 3 us). Flagged launches and launches whose witness is off 1.2 GHz by more than
0.5 percent (light load rule) are dropped and counted; a witness below 1.194 or above 1.2211 GHz (beyond one 15 MHz step) stops the run, as do throttle events
and temperatures above 85 C. raw = measured SM cycles per load; corrected = raw x 1.2 / witness (cycles at exactly 1200 MHz, i.e. time x 1.2 GHz)."""
import csv, json, os, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'config'))
import gpucfg, phaseA_run as A  # noqa: E402

BIN = '/dev/shm/t75/pl/chase'


def main(work):
    os.makedirs(work, exist_ok=True)
    cfg = gpucfg.load(int(os.environ.get('TTU_GPU', '0'))); idx = cfg.index
    env = dict(cfg.env(), CHASE_FLUSH_MB=str(A.FLUSH_MB), CHASE_REPS='21')
    ts = time.strftime('%Y%m%dT%H%M%S'); rows = []
    for kb, mode in A.CHASE:
        A.gpu_free(idx); A.cool(idx)
        out = '%s/chase_%s_%d_%s.json' % (work, mode, kb, ts); smi = out[:-5] + '_smi.csv'
        p = A.sampled(idx, [BIN, str(kb), mode, out], smi, env, 60)
        if p.returncode: sys.exit('STOP: chase %d %s exit %d %s' % (kb, mode, p.returncode, p.stderr[-300:]))
        j = json.load(open(out)); cs = A.clockstats(smi)
        n = j['timed_loads']; keep, gap, off = [], 0, 0; wits = []
        for k in range(1, len(j['cycles_per_load'])):
            cpl, gt, (wc, wn) = j['cycles_per_load'][k], j['gt_ns'][k], j['wit'][k]
            f = wc / wn; wits.append(f)
            if not 1.194 <= f <= 1.2211: sys.exit('STOP: chase %d %s launch %d witness %.4f GHz beyond one step' % (kb, mode, k, f))
            if abs(gt - cpl * n / f) > 3000: gap += 1
            elif abs(f / 1.2 - 1) > 0.005: off += 1
            else: keep.append((cpl, cpl * 1.2 / f))
        bad = [r for r in cs.get('throttle_reasons', []) if r not in ('0x0000000000000000', '0x0000000000000001')]
        if bad or cs.get('temp_c_max', 0) > 85: sys.exit('STOP: chase %d %s throttle %s temp %s' % (kb, mode, bad, cs.get('temp_c_max')))
        r = dict(size_kb=kb, mode=mode, launches=len(keep), dropped_gap=gap, dropped_witness=off, raw_cyc=st.median(x for x, _ in keep), raw_min=min(x for x, _ in keep),
                 raw_max=max(x for x, _ in keep), corrected_cyc=st.median(y for _, y in keep), wit_ghz=st.median(wits), wit_min=min(wits), wit_max=max(wits), raw_file=os.path.basename(out), **cs)
        rows.append(r)
        print('chase %6d KB %-5s raw %7.1f corrected %7.1f cyc/load  wit %.4f GHz  dropped %d gap %d wit  %s W %s C mem %s' % (
            kb, mode, r['raw_cyc'], r['corrected_cyc'], r['wit_ghz'], gap, off, cs.get('power_w_max'), cs.get('temp_c_max'), cs.get('mem_mhz_med')), flush=True)
    with open('%s/chase1200_%s.csv' % (work, ts), 'x', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    with open('%s/chase1200_%s.json' % (work, ts), 'x') as f: json.dump(rows, f, indent=1)
    print('done', ts)


if __name__ == '__main__':
    main(sys.argv[1])
