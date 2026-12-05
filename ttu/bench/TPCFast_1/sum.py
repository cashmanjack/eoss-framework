"""The loop kernel with nothing stored per ray (predictions: model/tpcfast/predictions.md, task 4). Build: build_patch ... --coal --hoist --lean-ld --same-record --sumonly,
255 rounds. Per lane one record after the last round: OR of the hit, primitive and t words over all rounds, and OR ^ AND of all three (must be 0). RTX 4090, GPU 1.
    sum.py build | gate | first | go | report FILE        (run.py build must have made the host first)"""
import json, os, statistics as st, subprocess, sys
import numpy as np
import run as M
C, TOP, RAW, G, FILL, BLOCK = M.C, M.TOP, M.RAW, M.G, M.FILL, M.BLOCK_OF_SM
R = 255
CASES = ['miss4', 'miss16', 'hit_soup']
RUNS = [(c, w, 'solo', '0,0') for c in CASES for w in (8, 13, 20)] + ([] if os.environ.get('SUM_NOFILTER') else [(c, 20, p, s) for c in CASES for p, s in M.PLACES[1:]])


NOF = bool(os.environ.get('SUM_NOFILTER'))      # one block, no SM filter (one SM only)
if NOF:
    G, BLOCK = 1, {0: 0}


def binp(stage): return '%s/sum%s_s%d' % (TOP, 'nf' if NOF else '', stage)


def rays(case, w):
    rs = M.CASE[case][1]
    f = '%s/sumrays_%s_w%d_g%d.bin' % (TOP, rs, w, G)
    if not os.path.exists(f):
        one = np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4') if rs == 'par' else M.S1.base_rays(0.0, 1)[0]
        with open(f, 'xb') as o:
            np.tile(one, (G * 32 * w, 1)).astype('<f4').tofile(o)
    return f


def args(case, w, sms, repeat):
    scene, _, opaque, _ = M.CASE[case]
    return ['--scene', scene, '--warps', str(w), '--blockrays', '--slim', '--loop', '--blocks', str(G), '--repeat', str(repeat), '--quick', '--coal'] + ([] if NOF else ['--sms', sms]) + (['--gopaque'] if opaque else [])


def build():
    for stage in (0, 1):
        p = subprocess.run([C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', TOP + '/setup3', '--slim', '--remap', '--compact-out', '--regs', '96', '--max-out', '61', '--loop', str(M.K),
                            '--outer', str(R), '--stride', '0', '--same-record', '--coal', '--hoist', '--lean-ld', '--sumonly', '--out', binp(stage)] + ([] if NOF else ['--smfilter']), capture_output=True, text=True, env=C.ENV)
        if p.returncode: sys.exit(p.stdout[-2000:] + p.stderr[-2000:])
        c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', binp(stage)], capture_output=True, text=True, env=C.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED\n' + c.stdout[-3000:])
        print('stage', stage, 'check_seq ALL PASS', open(binp(stage) + '.checked').read().strip()[:16])


def gate():
    cases = [(binp(0), ['file:' + rays(c, w), 'zero', '%s/s0_sum_%s_w%d_%s.json' % (RAW, c, w, C.stamp())] + args(c, w, '0,0' if NOF else '0,1', 2)) for c in CASES for w in (8, 13, 20)]
    print('stage 0 passed, %d cases' % stagegate_suite(cases))


def stagegate_suite(cases): return M.stagegate.suite(binp(1), cases, M.WRAP, env=C.ENV)


def run(label, case, w, sms, repeat=5):
    C.idle()
    out = '%s/%s_sum_%s_w%d_%s.json' % (RAW, label, case, w, C.stamp())
    fin, ref = '%s/fin_%s.bin' % (TOP, C.stamp()), '%s/ref_%s.bin' % (TOP, C.stamp())
    p = subprocess.run([C.VENV, M.WRAP, binp(1), 'file:' + rays(case, w), 'zero', out] + args(case, w, sms, repeat) + ['--dump-final', fin, '--dump-ref', ref], capture_output=True, text=True, env=C.ENV, timeout=90)
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    a = np.fromfile(fin, np.uint32).reshape(G, 32 * w, 14); r = np.fromfile(ref, np.uint32).reshape(G, 32 * w, 8)
    os.remove(fin); os.remove(ref)
    ran = sorted({BLOCK[int(x)] for x in sms.split(',')})
    done = [b for b in range(G) if (a[b, :, 13] != FILL).any()]
    if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done, ran, out))
    x, y = a[ran].reshape(-1, 14), r[ran].reshape(-1, 8)
    h = y[:, 0] == 1
    bad = int((x[:, 13] != 0).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad or float(h.mean()) != M.CASE[case][3]: sys.exit('STOP: %d wrong, unstored or differing between rounds, hit %f (%s)' % (bad, h.mean(), out))
    ms = [l['ms'] for l in json.load(open(out))['launches']]
    return dict(case=case, warps=w, sms=sms, rays=len(ran) * 32 * w * R, ms=st.median(ms[1:] or ms), launch_ms=ms, file=out)


def first():
    for c in CASES:
        for w in (8, 13, 20):
            x = run('first', c, w, '0,0', repeat=1)
            print(c, w, 'ok: %.2f ms, %.1f rays/us' % (x['ms'], x['rays'] / x['ms'] / 1000), flush=True)


def go():
    res = [dict(run('go%d' % rep, c, w, s), where=p, rep=rep) for rep in range(3) for c, w, p, s in RUNS]
    f = '%s/sumsummary_%s.json' % (RAW, C.stamp()); json.dump(res, open(f, 'x')); report(f)


def report(f):
    res = json.load(open(f))
    rate = lambda c, w, p: [x['rays'] / x['ms'] / 1000 for x in res if (x['case'], x['warps'], x['where']) == (c, w, p)]
    for c in CASES:
        base = st.median(rate(c, 20, 'solo'))
        if NOF:
            print('%-9s no filter, one SM rays/us at 8, 13, 20 warps: %s' % (c, ' '.join('%.1f (%.1f to %.1f)' % (st.median(rate(c, w, 'solo')), min(rate(c, w, 'solo')), max(rate(c, w, 'solo'))) for w in (8, 13, 20))))
            continue
        print('%-9s one SM rays/us at 8, 13, 20 warps: %s   20 warps: sibling %.2f, two TPCs %.2f' % (c, ' '.join('%.1f (%.1f to %.1f)' % (st.median(rate(c, w, 'solo')), min(rate(c, w, 'solo')), max(rate(c, w, 'solo'))) for w in (8, 13, 20)),
              st.median(rate(c, 20, 'sib')) / base, st.median(rate(c, 20, 'other')) / base))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'report': report(sys.argv[2])
    else: dict(build=build, gate=gate, first=first, go=go)[cmd]()
