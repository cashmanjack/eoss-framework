"""Memory_5 (counters only) on the RTX 2060: do the traversal unit's L1 accesses stay in the querying SM's L1?

    mem5_run.py OUTDIR BUILDDIR        BUILDDIR/ias75_s0|s1 (--clock --compact-out --smfilter --sleepb 20000). env: TTU_GPU, LAPTOP_TTU_APPROVED

30 blocks (one per SM), only the block on the chosen SM runs the group (the others load inputs and exit). soup:100000, 16 warps, 512 distinct rays.
RT L1 sectors = stage 1 minus stage 0 of the same build: summed over all SMs (dSum) and on the busiest SM (dMax). dMax / dSum = 1: all in one L1; 0.5: split over two.
Gates: stage 0 (30 blocks) through the stage gate; stage 1 first as 2 blocks, 1 warp. Exactness: the running block's first warp equals OptiX for every run.
No timing is used. Raw files never overwritten; the first failure stops the runner.
"""
import csv, io, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
RUN = os.path.join(ROOT, 'ttu', 'harness', 'setup3', 'run.py')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Memory_4'))
import stagegate, phaseD_run  # noqa: E402
from prep import make_rays  # noqa: E402

NAMES = ['l1tex__t_sectors', 'l1tex__t_sectors_pipe_lsu', 'l1tex__m_xbar2l1tex_read_sectors']
M = ','.join('%s.%s' % (n, k) for n in NAMES for k in ('sum', 'max'))
SMS = [0, 1, 6]; REPS = 3


def rows(path):
    t = open(path).read(); r = list(csv.reader(io.StringIO(t[t.index('"ID"'):])))
    d = dict(zip(r[0], [x for x in r[2:] if x and x[0].isdigit()][-1]))
    return {m: float(d[m].replace(',', '')) for m in M.split(',')}


def go(binp, rays, pre, extra):
    p = subprocess.run([sys.executable, RUN, binp, rays, 'zero', pre + '.json', '--ias', '--sm75', '--scene', 'soup:100000', '--repeat', '3'] + extra, capture_output=True, text=True, timeout=200)
    with open(pre + '.txt', 'x') as f: f.write(p.stdout + '\n--- stderr\n' + p.stderr)
    if p.returncode or 'ttu_one: no error' not in p.stdout: sys.exit('STOP: run failed (exit %d), see %s.txt' % (p.returncode, pre))
    return json.load(open(pre + '.json'))


def main(outdir, bdir):
    outdir = os.path.abspath(outdir); os.makedirs(outdir, exist_ok=False)
    s0, s1 = os.path.join(bdir, 'ias75_s0'), os.path.join(bdir, 'ias75_s1')
    rf = os.path.join(outdir, 'rays.bin'); make_rays(512, 2026).tofile(rf); rays = 'file:' + rf
    base = ['--ias', '--sm75', '--scene', 'soup:100000', '--repeat', '3']
    stagegate.suite(s1, [(s0, [rays, 'zero', os.path.join(outdir, 'gate_s0_b30.json')] + base + ['--warps', '16', '--blocks', '30', '--sms', '0,0']),
                         (s0, [rays, 'zero', os.path.join(outdir, 'gate_s0_b2.json')] + base + ['--warps', '1', '--blocks', '2', '--sms', '0,0'])], RUN)
    j = go(s1, rays, os.path.join(outdir, 'gate_s1_b2'), ['--warps', '1', '--blocks', '2', '--sms', '0,0'])
    n, bad = phaseD_run.check_results(j, 'any')
    if bad or n != 32 or not all(l['same_as_first'] for l in j['launches']): sys.exit('STOP: 2 block gate: lanes %d bad %s' % (n, bad[:3]))
    print('gate passed (2 blocks, 1 warp: 32/32 equal OptiX)', flush=True)
    print('%3s %3s | %10s %10s %6s | %10s %10s %6s' % ('SM', 'rep', 'dSum', 'dMax', 'ratio', 'fill dSum', 'fill dMax', 'ratio'))
    for rep in range(REPS):
        for sm in SMS:
            c = {}
            for s, b in ((0, s0), (1, s1)):
                pre = os.path.join(outdir, 's%d_sm%d_rep%d' % (s, sm, rep))
                j = go(b, rays, pre, ['--warps', '16', '--blocks', '30', '--sms', '%d,%d' % (sm, sm), '--ncu', M, '--ncu-out', pre + '.csv', '--ncu-skip', '2'])
                if s == 1:
                    n, bad = phaseD_run.check_results(j, 'any')
                    if bad or n != 32 or not all(l['same_as_first'] for l in j['launches']): sys.exit('STOP: %s lanes %d bad %s' % (pre, n, bad[:3]))
                c[s] = rows(pre + '.csv')
            d = lambda k: c[1][k] - c[0][k]
            a, m, fa, fm = d(NAMES[0] + '.sum'), d(NAMES[0] + '.max'), d(NAMES[2] + '.sum'), d(NAMES[2] + '.max')
            print('%3d %3d | %10.0f %10.0f %6.2f | %10.0f %10.0f %6.2f' % (sm, rep, a, m, m / a, fa, fm, fm / fa), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])
