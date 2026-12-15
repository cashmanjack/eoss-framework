"""Memory_2 counter method, revisited (2026-12-15, Cashman-laptop): how much do the fill counts move from run to run, and is the single session build a fair denominator?

    mem2_repeat.py OUTDIR BUILDROOT REPS      BUILDROOT/{clk,clkco,clktw}/ias75_s0|s1 (--clock; --clock --compact-out; --clock --twice --compact-out)

Same scene, rays, warps and counters as mem2_run.py. Each (R, seed) point is profiled REPS times for: s0/s1 of the single session build with all outputs stored (c),
of the single session build with the same reduced outputs as the two session build (o), and of the two session build (t). Stage 0 gate and one warp first, as before.
The first warp's answers must be equal between c, o and t builds in every run. Raw files timestamped, never overwritten.
"""
import json, os, subprocess, sys, time
import mem2_run as m
import stagegate
import numpy as np

TAGS = [('s0c', 'clk', 0), ('s1c', 'clk', 1), ('s0o', 'clkco', 0), ('s1o', 'clkco', 1), ('s0t', 'clktw', 0), ('s1t', 'clktw', 1)]
RS = [1, 4, 8, 16, 24, 32, 48, 96]


def main(outdir, broot, reps):
    outdir = os.path.abspath(outdir); os.makedirs(outdir, exist_ok=False)
    b = lambda d, s: os.path.join(broot, d, 'ias75_s%d' % s)
    base = ['--ias', '--sm75', '--scene', 'soup:100000', '--repeat', '3']
    pools = {sd: m.make_rays(512, sd) for sd in m.SEEDS}
    def rays(sd, idx, name):
        f = os.path.join(outdir, name)
        if not os.path.exists(f): pools[sd][idx].tofile(f)
        return 'file:' + f
    r16 = rays(2026, np.arange(32 * m.W) % 512, 'gate16.bin'); r1 = rays(2026, np.arange(32), 'gate1.bin')
    stagegate.suite(b('clkco', 1), [(b('clkco', 0), [r16, 'zero', os.path.join(outdir, 'gate_s0.json')] + base + ['--warps', str(m.W)]),
                                    (b('clkco', 0), [r1, 'zero', os.path.join(outdir, 'gate_s0w1.json')] + base + ['--warps', '1'])], m.RUN)
    for d in ('clk', 'clkco', 'clktw'):   # clk and clktw passed their stage 0 gate in mem2_run.py for these hashes; the wrapper refuses otherwise
        m.go([sys.executable, m.RUN, b(d, 1), r1, 'zero', os.path.join(outdir, 'gate_%s_s1w1.json' % d)] + base + ['--warps', '1'], os.path.join(outdir, 'gate_%s_s1w1.txt' % d))
    print('gates passed', flush=True)
    for rep in range(reps):
        for R in RS:
            for sd in m.SEEDS:
                r = rays(sd, np.arange(32 * m.W) % R, 'rays_%d_%d.bin' % (R, sd)); sig = {}
                for tag, d, s in TAGS:
                    pre = os.path.join(outdir, '%s_%d_%d_rep%d' % (tag, R, sd, rep))
                    m.go([sys.executable, m.RUN, b(d, s), r, 'zero', pre + '.json'] + base + ['--warps', str(m.W), '--ncu', m.M, '--ncu-out', pre + '.csv', '--ncu-skip', '2'], pre + '.txt')
                    j = json.load(open(pre + '.json'))
                    if j['ttu_status'] != 'no error' or (s == 1 and not all(l['same_as_first'] for l in j['launches'])): sys.exit('STOP: %s not stable or error' % pre)
                    if s == 1: sig[tag] = [[o[i] for i in (3, 24, 25, 40, 41)] for o in j['out']]
                if not (sig['s1c'] == sig['s1o'] == sig['s1t']): sys.exit('STOP: R %d seed %d: first warp answers differ between builds' % (R, sd))
        print('rep %d done %s, %s C' % (rep, time.strftime('%H:%M:%S'), subprocess.run(['nvidia-smi', '-i', os.environ.get('TTU_GPU', '0'), '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
