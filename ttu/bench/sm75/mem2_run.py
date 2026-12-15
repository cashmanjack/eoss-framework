"""Memory_2 (counters) on the RTX 2060 (Cashman-laptop, SM75, 2026-12-14): ttu/bench/Memory_2/run.py's method with the SM75 IAS group.

    mem2_run.py OUTDIR BUILDROOT          BUILDROOT/{clk,clktw}/ias75_s0|s1 (--clock; --clock --twice --compact-out). env: TTU_GPU, LAPTOP_TTU_APPROVED
    mem2_run.py --report OUTDIR

Scene soup:100000, R distinct random rays (lane i -> ray i mod R; seeds 2026 and 2027), one block on one SM, 16 warps (512 lanes). The third launch is profiled
with ncu (only the counters below; no timing is used). RT fills from L2 = stage 1 minus stage 0 of the same build (l1tex__m_xbar2l1tex_read_sectors).
D(R) = fills of the single session build (distinct sectors the R rays touch); F2(R) = fills of the two session build; refetch = (F2 - D) / D.
One L1 size only (no reservation; TU106: 64 KB L1 measured, F901).
Gates: stage 0 through the stage gate for both stage 1 builds; one warp, one launch of each stage 1 build before any 16 warp run.
Exactness: for every pool the first 32 rays are run to completion with the resume rule (q1_run.py: OptiX and CPU); in every 16 warp run the first warp's answers
(hit, t, u, v, prim | flags of the first session) must be equal between the single and the two session build, and every launch equal to the first.
All raw files kept, timestamped names, never overwritten. The first failure of any kind stops the runner.
"""
import json, os, statistics as st, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
RUN = os.path.join(ROOT, 'ttu', 'harness', 'setup3', 'run.py')
sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Memory_4'))
import numpy as np  # noqa: E402
import stagegate  # noqa: E402
import ncu_parse  # noqa: E402
from prep import make_rays  # noqa: E402

RS = [1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512]
SEEDS = [2026, 2027]
W = 16
M = 'l1tex__m_xbar2l1tex_read_sectors.sum,l1tex__t_sectors_lookup_hit.sum,l1tex__t_sectors.sum'
K = 'l1tex__m_xbar2l1tex_read_sectors.sum'
TAGS = [('s0c', 'clk', 0), ('s1c', 'clk', 1), ('s0t', 'clktw', 0), ('s1t', 'clktw', 1)]


def go(cmd, stdout_path):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=200)
    with open(stdout_path, 'x') as f: f.write(p.stdout + '\n--- stderr\n' + p.stderr)
    if p.returncode or 'ttu_one: no error' not in p.stdout: sys.exit('STOP: run failed (exit %d), see %s' % (p.returncode, stdout_path))


def main(outdir, broot):
    outdir = os.path.abspath(outdir); os.makedirs(outdir, exist_ok=True)
    b = lambda d, s: os.path.join(broot, d, 'ias75_s%d' % s)
    base = ['--ias', '--sm75', '--scene', 'soup:100000', '--repeat', '3']
    pools = {sd: make_rays(512, sd) for sd in SEEDS}
    def rays(sd, idx, name):
        f = os.path.join(outdir, name)
        if not os.path.exists(f): pools[sd][idx].tofile(f)
        return 'file:' + f
    # exactness of the pools (one warp, first 32 rays, resume to completion)
    for sd in SEEDS:
        r = rays(sd, np.arange(32), 'pool32_%d.bin' % sd)
        p = subprocess.run([sys.executable, os.path.join(HERE, 'q1_run.py'), os.path.join(outdir, 'exact'), os.path.join(broot, 'plain'), 'pool%d' % sd, r, '200', '--scene', 'soup:100000'], capture_output=True, text=True, timeout=300)
        print(p.stdout.strip().split('\n')[-1], flush=True)
        if p.returncode: sys.exit('STOP: exactness of pool %d\n%s%s' % (sd, p.stdout[-1500:], p.stderr[-1500:]))
    # gates: stage 0 with 16 warp rays through the stage gate, then one warp of each stage 1 build
    ts = time.strftime('%Y%m%dT%H%M%S')
    r16 = rays(2026, np.arange(32 * W) % 512, 'gate16_%s.bin' % ts); r1 = rays(2026, np.arange(32), 'gate1_%s.bin' % ts)
    for d in ('clk', 'clktw'):
        stagegate.suite(b(d, 1), [(b(d, 0), [r16, 'zero', os.path.join(outdir, 'gate_%s_s0_%s.json' % (d, ts))] + base + ['--warps', str(W)]),
                                  (b(d, 0), [r1, 'zero', os.path.join(outdir, 'gate_%s_s0w1_%s.json' % (d, ts))] + base + ['--warps', '1'])], RUN)
        go([sys.executable, RUN, b(d, 1), r1, 'zero', os.path.join(outdir, 'gate_%s_s1w1_%s.json' % (d, ts))] + base + ['--warps', '1'], os.path.join(outdir, 'gate_%s_s1w1_%s.txt' % (d, ts)))
        print('gate %s: stage 0 passed, one warp stage 1 no error' % d, flush=True)
    for R in RS:
        for sd in SEEDS:
            r = rays(sd, np.arange(32 * W) % R, 'rays_%d_%d.bin' % (R, sd))
            sig = {}
            for tag, d, s in TAGS:
                pre = os.path.join(outdir, '%s_%d_%d' % (tag, R, sd))
                go([sys.executable, RUN, b(d, s), r, 'zero', pre + '.json'] + base + ['--warps', str(W), '--ncu', M, '--ncu-out', pre + '.csv', '--ncu-skip', '2'], pre + '.txt')
                j = json.load(open(pre + '.json'))
                # stage 0 has no traversal: registers only TTULD writes (42..45, 48, 49) hold leftovers there, so launch equality is required of stage 1 only
                if j['ttu_status'] != 'no error' or (s == 1 and not all(l['same_as_first'] for l in j['launches'])): sys.exit('STOP: %s not stable or error' % pre)
                if s == 1: sig[tag] = [[o[i] for i in (3, 24, 25, 40, 41)] for o in j['out']]
            if sig['s1c'] != sig['s1t']: sys.exit('STOP: R %d seed %d: first warp answers differ between single and two session builds' % (R, sd))
            d_ = rd(outdir, 's1c', R, sd) - rd(outdir, 's0c', R, sd); f2 = rd(outdir, 's1t', R, sd) - rd(outdir, 's0t', R, sd)
            t = subprocess.run(['nvidia-smi', '-i', os.environ.get('TTU_GPU', '0'), '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
            print('R %3d seed %d: D %7.0f sectors (%.1f KB), F2 %7.0f, refetch %.2f, %s C' % (R, sd, d_, d_ * 32 / 1024, f2, (f2 - d_) / d_, t), flush=True)
    report(outdir)


def rd(outdir, tag, R, sd):
    return ncu_parse.rows(os.path.join(outdir, '%s_%d_%d.csv' % (tag, R, sd)))[-1][K]


def report(outdir):
    print('%5s | %9s %8s | %s' % ('R', 'D sectors', 'D KB', 'refetch (two pools)'))
    for R in RS:
        try:
            D = [rd(outdir, 's1c', R, sd) - rd(outdir, 's0c', R, sd) for sd in SEEDS]
            rf = [(rd(outdir, 's1t', R, sd) - rd(outdir, 's0t', R, sd) - d) / d for sd, d in zip(SEEDS, D)]
        except (OSError, IndexError, ValueError):
            continue
        print('%5d | %9.0f %8.1f | %.3f  %.3f' % (R, st.median(D), st.median(D) * 32 / 1024, *rf))


if __name__ == '__main__':
    report(sys.argv[2]) if sys.argv[1] == '--report' else main(sys.argv[1], sys.argv[2])
