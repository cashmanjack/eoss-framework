"""ShortCeil_1: short query ceiling of one TPC's RT unit (predictions: model/predictions_shortq_ceiling.md). RTX 6000 Ada, GPU 1 (triton).
The nothing-stored loop kernel (TPCFast_1/sum.py build: --sumonly, 255 rounds), 142 blocks, blocks on the chosen SMs by --sm-set (block b on SM 2b below 71, then 2(b-71)+1).
Stage gate before stage 1; every ray of every running block compared with OptiX; stop at the first fault, hang or wrong result. /usr/bin/python3 (needs numpy).

    run.py build | var | gate | first | go | report FILE
"""
import importlib.util, json, os, statistics as st, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('tf2', os.path.join(HERE, '..', 'TPCFast_2', 'run.py')); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
T1 = sys.modules['run']   # TPCFast_1's module (TPCFast_2 and sum.py share it)
T1.G = 142
BASE = '/dev/shm/shortceil'; T1.TOP = BASE; T1.RAW = os.path.join(T1.C.ROOT, 'notes', 'shortceil')
sp2 = importlib.util.spec_from_file_location('tsum', os.path.join(HERE, '..', 'TPCFast_1', 'sum.py')); S = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(S)
C, G, RAW, FILL = T1.C, 142, T1.RAW, T1.FILL
S.G = G
R = S.R
CASES = {'miss1': ('par:1:s', False, 0.0), 'miss2': ('par:2:s', False, 0.0), 'miss4': ('par:4:s', False, 0.0), 'hit1': ('tri1', True, 1.0), 'miss1024': ('par:1024:s', False, 0.0)}
WARPS = [1, 2, 4, 6, 8, 13, 16, 20]   # 21 warps: "too many resources requested for launch" (stage 0 build, 2026-12-06), 20 is the most a block of this kernel can have
NT = [1, 2, 4, 8, 16, 32, 64, 71]


def sm_block(s): return s // 2 if s % 2 == 0 else 71 + s // 2


def smlist(n, mode): return [x for k in range(n) for x in ((2 * k, 2 * k + 1) if mode == 'pair' else (2 * k,))]


def rays(w):
    f = '%s/rays_par_w%d_g%d.bin' % (BASE, w, G)
    if not os.path.exists(f):
        with open(f, 'xb') as o: np.tile(np.array([0, 0, -1, 0, 0, 0, 1, 1e16], '<f4'), (G * 32 * w, 1)).tofile(o)
    return f


def args(case, w, sms, repeat, active=32):
    scene, opaque, _ = CASES[case]
    return ([] if active == 32 else ['--wactive', str(active)]) + ['--scene', scene, '--warps', str(w), '--blockrays', '--slim', '--loop', '--blocks', str(G), '--repeat', str(repeat), '--quick', '--coal', '--sms', '0,0', '--sm-set', ','.join(map(str, sms))] + (['--gopaque'] if opaque else [])


def build():
    os.makedirs(BASE)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', BASE + '/setup3', C.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', BASE + '/setup3_dev.ptx', C.S3 + '/setup3_dev.cu'], check=True, env=C.ENV, capture_output=True)
    open(BASE + '/words.txt', 'w').write(' '.join(T1.T.words_of('none')) + '\n')
    S.build()


def gate(cases=None):
    cs = cases or [(c, w) for c in CASES for w in ([20] if c == 'miss1024' else WARPS)]
    lst = [(S.binp(0), ['file:' + rays(w), 'zero', '%s/s0_%s_w%d_%s.json' % (RAW, c, w, C.stamp())] + args(c, w, [0, 1], 2)) for c, w in cs]
    lst += [(S.binp(0), ['file:' + rays(20), 'zero', '%s/s0_%s_all_%s.json' % (RAW, c, C.stamp())] + args(c, 20, list(range(142)), 2)) for c in CASES]
    print('stage 0 passed, %d cases' % S.stagegate_suite(lst), flush=True)


def run(label, case, w, sms, repeat=5, clock=False, active=32, energy=0):
    C.idle()
    out = '%s/%s_%s_w%d_n%d_%s.json' % (RAW, label, case, w, len(sms), C.stamp())
    fin, ref = '%s/fin_%s.bin' % (BASE, C.stamp()), '%s/ref_%s.bin' % (BASE, C.stamp())
    clk = subprocess.Popen(['nvidia-smi', '-i', '1', '--query-gpu=clocks.sm,utilization.gpu,power.draw', '--format=csv,noheader,nounits', '-lms', '20'], stdout=subprocess.PIPE, text=True) if clock else None
    try:
        p = subprocess.run([C.VENV, T1.WRAP, S.binp(1), 'file:' + rays(w), 'zero', out] + args(case, w, sms, repeat, active) + (['--energy', str(energy)] if energy else []) + ['--dump-final', fin, '--dump-ref', ref], capture_output=True, text=True, env=C.ENV, timeout=90)
    finally:
        o = clk.communicate(timeout=10)[0] if clk and not clk.terminate() else ''
    if p.returncode or 'exit 0' not in p.stdout or 'no error' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (out, p.stdout[-3000:], p.stderr[-2000:]))
    a = np.fromfile(fin, np.uint32).reshape(G, 32 * w, 14); r = np.fromfile(ref, np.uint32).reshape(G, 32 * w, 8)
    os.remove(fin); os.remove(ref)
    ran = sorted({sm_block(s) for s in sms})
    done = [b for b in range(G) if (a[b, :, 13] != FILL).any()]
    if done != ran: sys.exit('STOP: blocks %s ran, expected %s (%s)' % (done[:8], ran[:8], out))
    act = (np.arange(32 * w) % 32) < active
    if active < 32 and not (a[ran][:, ~act, 13] == FILL).all(): sys.exit('STOP: a masked lane stored (%s)' % out)
    x, y = a[ran][:, act].reshape(-1, 14), r[ran][:, act].reshape(-1, 8)
    h = y[:, 0] == 1
    bad = int((x[:, 13] != 0).sum()) + int(((x[:, 0] & 1) != y[:, 0]).sum()) + int(((x[h, 3] & 0x1fffffff) != y[h, 2]).sum()) + int((np.abs(x[h, 4].view('<f4')) != y[h, 1].view('<f4')).sum())
    if bad or float(h.mean()) != CASES[case][2]: sys.exit('STOP: %d wrong, unstored or differing between rounds, hit %f (%s)' % (bad, h.mean(), out))
    ms = [l['ms'] for l in json.load(open(out))['launches']]
    busy = [(int(l.split(',')[0]), float(l.split(',')[2])) for l in o.split('\n') if l.strip() and int(l.split(',')[1]) > 0]
    en = [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith('ENERGY ')]
    return dict(energy=en[0] if en else None, active=active, case=case, warps=w, nsm=len(sms), rays=len(ran) * int(act.sum()) * R, ms=st.median(ms[1:] or ms), launch_ms=ms, clocks=[c for c, _ in busy], power=[q for _, q in busy], file=out)


def lanes_gate():
    lst = [(S.binp(0), ['file:' + rays(20), 'zero', '%s/s0_lanes_%d_%s.json' % (RAW, a, C.stamp())] + args('miss4', 20, sms, 2, a)) for a in (16, 8, 4, 2, 1) for sms in ([0, 1], list(range(142)))]
    print('stage 0 passed (lane shapes), %d cases' % S.stagegate_suite(lst), flush=True)


def lanes():
    """active lanes per warp (the others leave before any TTU code): one SM and the sibling pair, 20 warps, miss on 4 triangles and the hit: per ray or per session limit? smallest first."""
    lanes_gate(); res, f = [], '%s/lanes_%s.json' % (RAW, C.stamp())
    for rep in range(3):
        for a in (1, 2, 4, 8, 16, 32):
            for c in ('miss4', 'hit1'):
                for sms in ([0], [0, 1]): res.append(dict(run('lanes%d' % rep, c, 20, sms, active=a), rep=rep))
    json.dump(res, open(f, 'x'))
    for c in ('miss4', 'hit1'):
        for n in (1, 2):
            print(c, n, 'SM, rays/us by active lanes:', '  '.join('%d: %.1f (%.2f us per warp session per SM)' % (a, st.median([x['rays'] / x['ms'] / 1000 for x in res if (x['case'], x['nsm'], x['active']) == (c, n, a)]), 1 / (st.median([x['rays'] / x['ms'] / 1000 for x in res if (x['case'], x['nsm'], x['active']) == (c, n, a)]) / a / n / 1) , ) for a in (1, 2, 4, 8, 16, 32)), flush=True)


def sust():
    """sustained runs (1,500 launches, about 2.2 s) for a valid clock and power reading: one SM, one TPC pair, 8, 35 and 71 TPCs, miss on 4 triangles, 20 warps."""
    res, f = [], '%s/sust_%s.json' % (RAW, C.stamp())
    for n in (1, 2, 16, 71):
        for mode in ('pair',):
            sms = smlist(n, mode)
            x = run('sust', 'miss4', 20, sms, repeat=5, clock=True, energy=3); res.append(x)
            k = len(x['clocks']); h = slice(k // 2, None)
            e = x['energy']; print('   NVML energy loop: %d launches in %.2f s, %.1f W, SM clock mean %.0f MHz, rays/us over the loop %.1f' % (e['launches'], e['s'], e['mJ'] / 1000 / e['s'], e['sm_mhz_mean'], e['launches'] * x['rays'] / e['s'] / 1e6), flush=True)
            print('%3d TPC %3d SM: %.1f rays/us (launch median), per SM %.1f, clock second half median %d MHz (range %d to %d, %d samples), power %.0f W (second half mean), launches %d' % (n, len(sms), x['rays'] / x['ms'] / 1000, x['rays'] / x['ms'] / 1000 / len(sms), st.median(x['clocks'][h]), min(x['clocks'][h]), max(x['clocks'][h]), k, st.mean(x['power'][h]), len(x['launch_ms'])), flush=True)
    json.dump(res, open(f, 'x'))


def var():
    """one warp, hit (tri1) and miss (par:1024:s), one SM, then the sibling pair: equal to OptiX (run() compares every ray)."""
    for c in ('hit1', 'miss1024'):
        for sms in ([0], [0, 1]):
            x = run('var', c, 1, sms, repeat=2)
            print('variant %-8s %d SM: %d rays equal OptiX, %.1f rays/us' % (c, len(sms), x['rays'], x['rays'] / x['ms'] / 1000), flush=True)


def ladder():
    L = [('miss4', 1, [0]), ('hit1', 1, [0]), ('miss4', 20, [0]), ('hit1', 20, [0]), ('miss4', 20, [0, 1])]
    L += [(c, 20, smlist(n, 'pair')) for n in NT[1:] for c in ('miss4',)]
    return L


def first():
    for c, w, sms in ladder():
        x = run('first', c, w, sms, repeat=1)
        print('%-6s w %2d %3d SM ok: %.2f ms, %.1f rays/us' % (c, w, len(sms), x['ms'], x['rays'] / x['ms'] / 1000), flush=True)


def plan():
    P = []
    for c in ('miss4', 'hit1'):
        for w in WARPS:
            for sms in ([0], [0, 1]): P.append(('warps', c, w, sms))
    for c in ('miss1', 'miss2', 'miss4', 'hit1'):
        for n in NT:
            for mode in ('pair', 'one'):
                P.append(('tpc_' + mode, c, 20, smlist(n, mode)))
    return P


def go():
    res, f = [], '%s/summary_%s.json' % (RAW, C.stamp())
    for rep in range(3):
        for grp, c, w, sms in plan():
            res.append(dict(run('go%d_%s' % (rep, grp), c, w, sms, repeat=5, clock=True), group=grp, rep=rep))
        print('rep', rep, 'ok', flush=True)
    json.dump(res, open(f, 'x')); report(f)


def report(f):
    res = json.load(open(f))
    def sel(grp, c, w, n): return [x for x in res if (x['group'], x['case'], x['warps'], x['nsm']) == (grp, c, w, n)]
    rate = lambda xs: [x['rays'] / x['ms'] / 1000 for x in xs]
    ck = lambda xs: st.median([c for x in xs for c in x['clocks']] or [0])
    pw = lambda xs: st.median([q for x in xs for q in x['power']] or [0])
    print('GPU RTX 6000 Ada, checksum kernel, K 32, 255 rounds; rays/us, median of 3 runs (5 launches each), clock = median SM MHz while busy, W = median board power')
    print('--- warps per SM (rows: case, SM count)')
    for c in ('miss4', 'hit1'):
        for n in (1, 2):
            print(c, n, 'SM:', '  '.join('w%d %.1f (%.0f MHz)' % (w, st.median(rate(sel('warps', c, w, n))), ck(sel('warps', c, w, n))) for w in WARPS))
    print('--- TPC scaling at 20 warps (pair = both SMs of n TPCs; one = SM 2k only)')
    for c in ('miss1', 'miss2', 'miss4', 'hit1'):
        for mode in ('pair', 'one'):
            print(c, mode)
            for n in NT:
                xs = sel('tpc_' + mode, c, 20, n * (2 if mode == 'pair' else 1))
                if not xs: continue
                tot = st.median(rate(xs)); per_sm = tot / xs[0]['nsm']; tpc = tot / n
                print('  %2d TPC %3d SM: total %8.1f (%.1f to %.1f)  per SM %6.1f  per TPC %6.1f  clock %d MHz  %d W' % (n, xs[0]['nsm'], tot, min(rate(xs)), max(rate(xs)), per_sm, tpc, ck(xs), pw(xs)))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'report': report(sys.argv[2])
    else: dict(build=build, var=var, gate=gate, first=first, go=go, lanes=lanes, sust=sust)[cmd]()
