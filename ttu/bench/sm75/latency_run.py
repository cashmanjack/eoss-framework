"""Latency_1, Latency_6 and Latency_2 on the RTX 2060 at a 1200 MHz lock (2026-12-15, Cashman-laptop; predictions model/predictions_2060.md items 1 to 3).

    latency_run.py OUTDIR BUILDROOT [--report]      BUILDROOT/{cg1,cg2}/ias75_s0|s1 (cg1: --clock --gtime; cg2: --clock --twice --compact-out --gtime)

One warp, 32 identical rays hitting one triangle. cg1 times the first traversal of a launch (L1 cold; L2 warm from the previous launch, or cold with --flush 32),
cg2 the second traversal in the same kernel (warm). 5 bursts of 60 launches per case, cooled to 65 C before each burst, through phaseD_run.run_case (nvidia-smi
log, 2 ms witness after each launch, globaltimer around the session, every lane against OptiX). The timed session is the one that returns the hit; a hit always comes
back with work pending (the F909 runs: a second session then returns nothing, and the first session's t is already the final one), so what is timed is one session
with the complete answer, as in the earlier Latency runs, not a query run until nothing is pending.
Dropped and counted: the first launch of a burst, launches the gap detector flags (timer span over cycles / witness by more than 2 us), launches whose witness is
off 1.2 GHz by more than 0.5 percent. STOP: witness outside 1.194 to 1.2211 GHz, a throttle reason other than none or idle, above 85 C, any lane unequal to OptiX.
raw = SM cycles; corrected = raw x 1.2 / witness."""
import glob, json, os, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import numpy as np  # noqa: E402
import phaseD_run as P, stagegate  # noqa: E402

SCENES = ['tri1', 'grid:16', 'grid:144', 'grid:2500', 'grid:12000', 'grid:60000']
BURSTS, REPEAT = 5, 60


def ray_for(scene, outdir):
    if scene == 'tri1': return 'hit'
    n = int(scene.split(':')[1]); k = int(np.ceil(np.sqrt(n))); c = 2.0 / k; i = (k // 2) * k + k // 2
    if i >= n: i = n // 2
    cx, cy = -1 + (i % k) * c + 0.5 * c, -1 + (i // k) * c + 0.37 * c
    f = os.path.join(outdir, 'ray_%s.bin' % scene.replace(':', '_'))
    if not os.path.exists(f): np.tile(np.array([cx, cy, 1, 0, 0, 0, -1, 1e16], np.float32), 32).tofile(f)
    return 'file:' + f


def args(scene, extra, repeat):
    return ['--ias', '--sm75', '--scene', scene, '--warps', '1', '--repeat', str(repeat)] + extra


def burst(outdir, name, binp, rays, a, witness=2000):
    log = P.run_case(outdir, {'name': name, 'build': binp, 'rays': rays, 'args': a, 'kind': 'hit', 'witness': witness, 'settle': 500})
    bad = [r for r in log['nvml']['reasons'] if r not in ('0x0000000000000000', '0x0000000000000001')]
    if bad or log['nvml']['temp_c_max'] > 85: sys.exit('STOP %s: throttle %s temp %s' % (name, bad, log['nvml']['temp_c_max']))
    for r in log['launches']:
        if r['wit_ghz'] and not 1.194 <= r['wit_ghz'] <= 1.2211: sys.exit('STOP %s: launch %d witness %.4f GHz beyond one step' % (name, r['launch'], r['wit_ghz']))
    return log


def main(outdir, broot):
    outdir = os.path.abspath(outdir); os.makedirs(outdir, exist_ok=False)
    b = lambda d, s: os.path.join(broot, d, 'ias75_s%d' % s)
    rays = {s: ray_for(s, outdir) for s in SCENES}
    for d in ('cg1', 'cg2'):   # stage 0 for every scene through the gate, then one stage 1 launch
        stagegate.suite(b(d, 1), [(b(d, 0), [rays[s], 'zero', os.path.join(outdir, 'gate_%s_%s.json' % (d, s.replace(':', '_'))), *args(s, [], 2)] + ['--dump-gas', os.path.join(outdir, 'gate_%s_%s.gas' % (d, s.replace(':', '_')))]) for s in SCENES], P.RUN)
        for s in SCENES:
            log = burst(outdir, 'first_%s_%s' % (d, s.replace(':', '_')), b(d, 1), rays[s], args(s, [], 1))
        print('gate %s passed: one launch per scene exact, one session' % d, flush=True)
    cases = [('warm', s, 'cg2', []) for s in SCENES] + [('l2', s, 'cg1', []) for s in SCENES] + [('cold', s, 'cg1', ['--flush', '32']) for s in SCENES]
    for rep in range(BURSTS):   # bursts interleave the cases, so a drift in conditions shows as spread inside every case
        for kind, s, d, extra in cases:
            burst(outdir, '%s_%s_b%d' % (kind, s.replace(':', '_'), rep), b(d, 1), rays[s], args(s, extra, REPEAT))
        burst(outdir, 'nowit_tri1_b%d' % rep, b('cg2', 1), rays['tri1'], args('tri1', [], REPEAT), witness=0)
    report(outdir)


def report(outdir):
    print('%-6s %-11s | %9s %9s | %-13s | %4s %7s %7s | %s' % ('case', 'scene', 'raw cyc', 'corr cyc', 'p10..p90 corr', 'n', 'gapdrop', 'witdrop', 'witness GHz'))
    out = []
    for kind in ('warm', 'l2', 'cold', 'nowit'):
        for s in SCENES:
            fs = sorted(glob.glob(os.path.join(outdir, '%s_%s_b?_*_summary.json' % (kind, s.replace(':', '_')))))
            if not fs: continue
            raw, cor, wits, gap, wd = [], [], [], 0, 0
            for f in fs:
                for r in json.load(open(f))['launches'][1:]:
                    w = r['wit_ghz']
                    if r['preempted']: gap += 1
                    elif w is None and kind == 'nowit': raw.append(r['cyc'][0])
                    elif w is None or abs(w / 1.2 - 1) > 0.005: wd += 1
                    else: raw.append(r['cyc'][0]); cor.append(r['cyc'][0] * 1.2 / w); wits.append(w)
            q = np.percentile(cor or raw, [10, 90])
            row = dict(case=kind, scene=s, raw=st.median(raw), corrected=st.median(cor) if cor else None, p10=q[0], p90=q[1], n=len(raw), gap_dropped=gap, witness_dropped=wd,
                       wit_min=min(wits) if wits else None, wit_max=max(wits) if wits else None)
            out.append(row)
            print('%-6s %-11s | %9.0f %9s | %6.0f..%-6.0f | %4d %7d %7d | %s' % (kind, s, row['raw'], '%.0f' % row['corrected'] if cor else '-', q[0], q[1], row['n'], gap, wd,
                                                                         '%.4f..%.4f' % (row['wit_min'], row['wit_max']) if wits else 'none'))
    f = os.path.join(outdir, 'latency_%s.json' % time.strftime('%Y%m%dT%H%M%S'))
    with open(f, 'x') as h: json.dump(out, h, indent=1)


if __name__ == '__main__':
    report(sys.argv[2]) if sys.argv[1] == '--report' else main(*sys.argv[1:3])
