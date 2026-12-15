"""Memory_5 (counters only) on the RTX 2060, with the resume referenced check (mem5_check.py). do the traversal unit's L1 accesses stay in the querying SM's L1?

    mem5_run2.py OUTDIR BUILDDIR PLAINDIR        BUILDDIR: --clock --compact-out --smfilter --sleepb 20000; PLAINDIR: plain IAS build. env: TTU_GPU, LAPTOP_TTU_APPROVED

1. Reference: 16 resume runs (one per warp of 32 rays of soup:100000, seed 2026) with the plain build, each OptiX and CPU equal at the end.
2. Gate: counter build stage 0 (30 blocks, 2 blocks), then stage 1 with 2 blocks, 1 warp, checked against the reference.
3. Negative test: the same stage 1 run with lane 5's ray changed must be caught; hand mutated copies of the good result must be caught.
4. Single session subset: the lanes whose reference first session left nothing pending, cycled to 512 rays, checked directly against OptiX.
5. Counts: as mem5_run.py, every run checked against the reference.
No timing is used. Raw files never overwritten; the first failure stops the runner.
"""
import copy, glob, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mem5_run as m1  # noqa: E402  (go, rows, NAMES, M, SMS, REPS, RUN)
import mem5_check, phaseD_run, stagegate  # noqa: E402
from prep import make_rays  # noqa: E402


def main(outdir, bdir, pdir):
    outdir = os.path.abspath(outdir); os.makedirs(outdir, exist_ok=False)
    s0, s1 = os.path.join(bdir, 'ias75_s0'), os.path.join(bdir, 'ias75_s1')
    pool = make_rays(512, 2026); rf = os.path.join(outdir, 'rays.bin'); pool.tofile(rf); rays = 'file:' + rf
    refs = []
    for w in range(16):
        f = os.path.join(outdir, 'rays_w%02d.bin' % w); pool[32 * w:32 * w + 32].tofile(f)
        p = subprocess.run([sys.executable, os.path.join(HERE, 'q1_run.py'), os.path.join(outdir, 'ref'), pdir, 'w%02d' % w, 'file:' + f, '200', '--scene', 'soup:100000', '--dump-gas', '{stage}.gas'], capture_output=True, text=True, timeout=300)
        if p.returncode: sys.exit('STOP: reference warp %d\n%s%s' % (w, p.stdout[-1500:], p.stderr[-1500:]))
        print(p.stdout.strip().split('\n')[-1], flush=True)
        g = glob.glob(os.path.join(outdir, 'ref', 'w%02d_*_s1.json' % w)); assert len(g) == 1
        rj = json.load(open(g[0])); refs.append((rj, mem5_check.Tree(rj, g[0][:-5] + '.gas')))
    base = ['--ias', '--sm75', '--scene', 'soup:100000', '--repeat', '3']
    stagegate.suite(s1, [(s0, [rays, 'zero', os.path.join(outdir, 'gate_s0_b30.json')] + base + ['--warps', '16', '--blocks', '30', '--sms', '0,0']),
                         (s0, [rays, 'zero', os.path.join(outdir, 'gate_s0_b2.json')] + base + ['--warps', '1', '--blocks', '2', '--sms', '0,0'])], m1.RUN)
    def checked(pre, rayarg, extra):   # a counter build run with its own tree dump
        j = m1.go(s1, rayarg, pre, extra + ['--dump-gas', pre + '.gas'])
        return j, mem5_check.Tree(j, pre + '.gas')
    good, gt = checked(os.path.join(outdir, 'gate_s1_b2'), rays, ['--warps', '1', '--blocks', '2', '--sms', '0,0'])
    n, bad = mem5_check.compare(good, gt, refs[:1])
    if bad or n != 32 or not all(l['same_as_first'] for l in good['launches']): sys.exit('STOP: 2 block gate: %d lanes, bad %s' % (n, bad[:4]))
    print('gate: 2 blocks 1 warp, 32/32 equal the finished reference first session', flush=True)
    # negative test on the unit: lane 5 traces another lane's ray; the check must name lane 5 and only lane 5
    wrong = pool.copy(); wrong[5] = pool[40]; wf = os.path.join(outdir, 'rays_wrong_lane5.bin'); wrong.tofile(wf)
    j, jt = checked(os.path.join(outdir, 'neg_s1_b2'), 'file:' + wf, ['--warps', '1', '--blocks', '2', '--sms', '0,0'])
    _, bad = mem5_check.compare(j, jt, refs[:1])
    if not bad or {b[1] for b in bad} != {5} or not any(b[2].startswith('registers') for b in bad): sys.exit('STOP: negative run not caught as expected: %s' % bad[:6])
    print('negative run (wrong ray in lane 5): caught, %s' % bad, flush=True)
    # hand mutated copies of the good result
    k = next(i for i, o in enumerate(good['out']) if o[3] == 1)
    for name, edit in (('t last bit', lambda x: x['out'][k].__setitem__(41, x['out'][k][41] ^ 1)), ('primitive', lambda x: x['out'][k].__setitem__(40, x['out'][k][40] ^ 1)),
                       ('hit flag', lambda x: x['out'][k].__setitem__(3, 0))):
        x = copy.deepcopy(good); edit(x); _, bad = mem5_check.compare(x, gt, refs[:1])
        if [b[1] for b in bad] != [k]: sys.exit('STOP: mutation %s not caught: %s' % (name, bad))
        print('mutation %-22s on lane %d: caught (%s)' % (name, k, bad[0][2]), flush=True)
    k, lo = next((i, lo) for i, o in enumerate(good['out']) for lo in (46, 48, 50, 52) if gt.canon_pair(o, lo, 7)[0] == 'node')
    for name, bit in (('pending node + 128 B', 1), ('pending high bits', 1 << 12)):
        x = copy.deepcopy(good); x['out'][k][lo if bit == 1 else lo + 1] ^= bit; _, bad = mem5_check.compare(x, gt, refs[:1])
        if [b[1] for b in bad] != [k]: sys.exit('STOP: mutation %s not caught: %s' % (name, bad))
        print('mutation %-22s on lane %d: caught (%s)' % (name, k, bad[0][2]), flush=True)
    # single session subset: direct OptiX check, independent of the resume comparison
    one = [32 * w + i for w in range(16) for i in range(32) if refs[w][0]['out'][i][43] == 0 and refs[w][0]['sm75_queries'][i] >= 0 and all(r['lanes'][i] is None for r in refs[w][0]['sm75_resume'])]
    hits = sum(refs[s // 32][0]['ref'][s % 32]['hit'] for s in one)
    print('rays finishing in one session: %d of 512 (%d hit)' % (len(one), hits), flush=True)
    if one:
        sf = os.path.join(outdir, 'rays_single.bin'); pool[np.array(one)[np.arange(512) % len(one)]].tofile(sf)
        j = m1.go(s1, 'file:' + sf, os.path.join(outdir, 'single_s1'), ['--warps', '16', '--blocks', '30', '--sms', '0,0'])
        n, bad = phaseD_run.check_results(j, 'any')
        wo = [o for o in j['warp_out']]; wbad = phaseD_run.check_results({'out': wo, 'ref': [j['ref'][(32 * w) % len(j['ref'])] for w in range(len(wo))]}, 'any')[1] if len(j['ref']) >= 512 else []
        if bad or wbad or n != 32: sys.exit('STOP: single session subset vs OptiX: %s %s' % (bad[:4], wbad[:4]))
        print('single session subset: first warp %d/32 equal OptiX directly; lane 0 of the other warps checked: %s' % (n - len(bad), 'yes' if len(j['ref']) >= 512 else 'no (host writes %d references)' % len(j['ref'])), flush=True)
    print('%3s %3s | %10s %10s %6s | %10s %10s %6s' % ('SM', 'rep', 'dSum', 'dMax', 'ratio', 'fill dSum', 'fill dMax', 'ratio'))
    N = m1.NAMES
    for rep in range(m1.REPS):
        for sm in m1.SMS:
            c = {}
            for s, b in ((0, s0), (1, s1)):
                pre = os.path.join(outdir, 's%d_sm%d_rep%d' % (s, sm, rep))
                j = m1.go(b, rays, pre, ['--warps', '16', '--blocks', '30', '--sms', '%d,%d' % (sm, sm), '--ncu', m1.M, '--ncu-out', pre + '.csv', '--ncu-skip', '2'] + (['--dump-gas', pre + '.gas'] if s == 1 else []))
                if s == 1:
                    n, bad = mem5_check.compare(j, mem5_check.Tree(j, pre + '.gas'), refs)
                    if bad or n != 48 or not all(l['same_as_first'] for l in j['launches']): sys.exit('STOP: %s: %d lanes, bad %s' % (pre, n, bad[:4]))
                c[s] = m1.rows(pre + '.csv')
            d = lambda k: c[1][k] - c[0][k]
            a, mx, fa, fm = d(N[0] + '.sum'), d(N[0] + '.max'), d(N[2] + '.sum'), d(N[2] + '.max')
            print('%3d %3d | %10.0f %10.0f %6.2f | %10.0f %10.0f %6.2f' % (sm, rep, a, mx, mx / a, fa, fm, fm / fa), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
