"""Memory_5 follow up: two SMs traversing at once, to see which SM takes the other half of the L1 accesses.

    mem5_pairs.py OUTDIR BUILDDIR REFDIR      BUILDDIR as mem5_run2.py (same hash, its gate passed there); REFDIR: a finished mem5_run2.py output directory

If SMs a and b are siblings sharing each other's L1, the busiest SM holds half of their combined traversal accesses; if they sit in different pairs, a quarter.
Same rays, scene and counters as mem5_run2.py; every run's answers (first warp, and lane 0 of every warp of both blocks) checked against the references. Counts only.
"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mem5_run as m1, mem5_check  # noqa: E402

PAIRS = [(0, 1), (0, 2), (2, 3), (1, 2)]; REPS = 2


def main(outdir, bdir, refdir):
    outdir = os.path.abspath(outdir); os.makedirs(outdir, exist_ok=False)
    s0, s1 = os.path.join(bdir, 'ias75_s0'), os.path.join(bdir, 'ias75_s1')
    rays = 'file:' + os.path.abspath(os.path.join(refdir, 'rays.bin'))
    refs = []
    for w in range(16):
        f = glob.glob(os.path.join(refdir, 'ref', 'w%02d_*_s1.json' % w))[0]; rj = json.load(open(f)); refs.append((rj, mem5_check.Tree(rj, f[:-5] + '.gas')))
    N = m1.NAMES
    print('%5s %3s | %10s %10s %6s | %10s %10s %6s' % ('SMs', 'rep', 'dSum', 'dMax', 'ratio', 'fill dSum', 'fill dMax', 'ratio'))
    for rep in range(REPS):
        for a_, b_ in PAIRS:
            c = {}
            for s, b in ((0, s0), (1, s1)):
                pre = os.path.join(outdir, 's%d_sm%d_%d_rep%d' % (s, a_, b_, rep))
                j = m1.go(b, rays, pre, ['--warps', '16', '--blocks', '30', '--sms', '%d,%d' % (a_, b_), '--ncu', m1.M, '--ncu-out', pre + '.csv', '--ncu-skip', '2'] + (['--dump-gas', pre + '.gas'] if s == 1 else []))
                if s == 1:
                    n, bad = mem5_check.compare(j, mem5_check.Tree(j, pre + '.gas'), refs)
                    if bad or n != 64 or not all(l['same_as_first'] for l in j['launches']): sys.exit('STOP: %s: %d lanes, bad %s' % (pre, n, bad[:4]))
                c[s] = m1.rows(pre + '.csv')
            d = lambda k: c[1][k] - c[0][k]
            x, mx, fx, fm = d(N[0] + '.sum'), d(N[0] + '.max'), d(N[2] + '.sum'), d(N[2] + '.max')
            print('%2d,%2d %3d | %10.0f %10.0f %6.2f | %10.0f %10.0f %6.2f' % (a_, b_, rep, x, mx, mx / x, fx, fm, fm / fx), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
