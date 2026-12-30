"""HwSw_2 (predictions: model/predictions_hwsw_2.md, committed first). RT unit kernel (persistent warps, four candidates per lane per iteration) against the software walk (plain and persistent) on the same OptiX tree.
RTX 6000 Ada GPU 1. Raw files in /dev/shm/hwsw2/raw (timestamped, never overwritten). Every GPU run goes through rtnn_run.py (stage 0 marker, idle GPU, timeout -k 2 30).
    /usr/bin/python3 run.py setup | gate WL | small WL | time WL [SIDE] | energy WL | table      (each step alone, never piped; set -o pipefail)
WL: u262 (uniform 262,144 points and queries, cap 64), u100k, u4m, u16m (100,000 / 4M / 16M points, 262,144 queries, cap 64, radius scaled as u1m), u1m (1M points, 262,144 queries, cap 64), porto (Porto 1M, 65,536 queries, cap 512)."""
import glob, importlib.util, json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


W1 = load_mod('w1', os.path.join(HERE, '..', 'Warp_1', 'run.py'))
sampler = load_mod('sampler', os.path.join(HERE, '..', 'Energy_2', 'sampler.py'))
TOP = '/dev/shm/hwsw2'; RAW = TOP + '/raw'
W1.TOP = TOP; W1.RAW = RAW
ROOT, RE, S3, VENV, ENV, WRAP, stagegate, sh, med = W1.ROOT, W1.RE, W1.S3, W1.VENV, W1.ENV, W1.WRAP, W1.stagegate, W1.sh, W1.med
SWH = '/dev/shm/swhw/'
SHAPES = [(4, 142), (8, 142), (12, 142), (14, 142), (8, 284), (8, 71), (8, 426), (8, 568), (8, 852), (16, 426), (4, 1136), (12, 568), (16, 284)]   # first six from the Warp_1 style grid, the rest added after the first u262 sweep (the software walk wants more resident warps)
WL = {
    'u262': dict(cap=64, total=262144, args=['--pts', '262144', '--r', repr(0.021), '--seed', '12'], full=['--warps', '8', '--blocks', '1024']),
    'u1m': dict(cap=64, total=262144, args=['--pts', '1000000', '--r', repr(float(__import__('numpy').float32(0.021 * (262144.0 / 1000000) ** (1 / 3)))), '--seed', '12'], full=['--warps', '8', '--blocks', '1024']),
    'u100k': dict(cap=64, total=262144, args=['--pts', '100000', '--r', repr(float(__import__('numpy').float32(0.021 * (262144.0 / 100000) ** (1 / 3)))), '--seed', '12'], full=['--warps', '8', '--blocks', '1024']),
    'u4m': dict(cap=64, total=262144, args=['--pts', '4000000', '--r', repr(float(__import__('numpy').float32(0.021 * (262144.0 / 4000000) ** (1 / 3)))), '--seed', '12'], full=['--warps', '8', '--blocks', '1024']),
    'u16m': dict(cap=64, total=262144, args=['--pts', '16000000', '--r', repr(float(__import__('numpy').float32(0.021 * (262144.0 / 16000000) ** (1 / 3)))), '--seed', '12'], full=['--warps', '8', '--blocks', '1024']),
    'porto': dict(cap=512, total=65536, args=['--load-pts', SWH + 'pts_porto.csv', '--load-q', SWH + 'q_porto.csv', '--r', '4.290468041290296e-06'], full=['--warps', '8', '--blocks', '256'])}
UNIT = ['s', 'q', 'sd', 'qd']   # one candidate per iteration / four per iteration, plain / persistent


def setup():
    os.makedirs(RAW, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    sh(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + RE, '-o', TOP + '/warp_host', HERE + '/hw_host.cu', '-lcuda', '-lpthread'])
    sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + RE, '-o', TOP + '/rtnn_dev.ptx', RE + '/rtnn_dev.cu'])
    t = W1.load_mod('tsem', ROOT + '/ttu/bench/Trav_sem/run.py')
    open(TOP + '/words.txt', 'w').write(' '.join(t.words_of('none')) + '\n')
    sh(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', ROOT + '/ttu/bench/Base_1/warm.cu'])
    print('setup done')


def bflags(v, cap): return ['--k', '1', '--cap', str(cap)] + (['--quad'] if v[0] == 'q' else []) + (['--dyn'] if v.endswith('d') else [])
def hflags(v, cap, shape=None):
    return ['--k', '1', '--cap', str(cap)] + (['--quad'] if v[0] == 'q' else []) + (['--dyn', '--dwarps', str(shape[0]), '--dblocks', str(shape[1])] if v.endswith('d') else [])
def bname(v, cap): return '%s/b_%s_c%d' % (TOP, v, cap)


def build_gate(v, cap):
    base = bname(v, cap)
    if os.path.exists(base + '_s1') and os.path.exists(stagegate.marker(base + '_s1')): return base + '_s1'
    for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, 1000)):
        sh([VENV, ROOT + '/ttu/bench/Warp_1/build_warp.py', '--stage', str(stage), '--bin', TOP + '/warp_host', '--out', base + what, '--rounds', str(rounds)] + bflags(v, cap))
        sh([VENV, S3 + '/check_seq.py', base + what])
    h = ['--mode', 'inject'] + hflags(v, cap, (2, 2))
    data = lambda r: ['--pts', '4096', '--r', str(r), '--seed', '7', '--warps', '4', '--blocks', '4']
    cases = [(base + '_s0', [RAW, 's0_%s_c%d' % (v, cap)] + h + data(0.9)), (base + '_s0', [RAW, 's0sel_%s_c%d' % (v, cap)] + h + data(0.25)),
             (base + 'r5_s0', [RAW, 's0r5_%s_c%d' % (v, cap)] + h + ['--inject-rounds', '5'] + data(0.9))]
    n = stagegate.suite(base + '_s1', cases, WRAP, env=ENV)
    print('%s cap %d: check_seq passed, stage 0 passed (%d cases)' % (v, cap, n), flush=True)
    return base + '_s1'


def invoke(build, label, extra):
    return W1.invoke(build, label, extra)


def common(w): return WL[w]['args']


def small(w):
    """One warp, hit and miss queries: every unit build and both software kernels, exact against the CPU lists."""
    c = WL[w]['cap']
    for tag in ('hit', 'miss'):
        ref = ['--ref', '%s/ref_%s_%s_small.bin' % (RAW, w, tag)]; miss = ['--miss'] if tag == 'miss' else []
        for v in UNIT:
            b = build_gate(v, c)
            j = invoke(b, 'small_%s_%s_%s' % (w, tag, v), ['--mode', 'real'] + hflags(v, c, (1, 1)) + common(w) + ['--warps', '1', '--blocks', '1'] + miss + ref)
            print('  %s %s unit %s one warp: 32 queries exact, neighbours/q %.2f' % (w, tag, v, j['mean_neighbours']), flush=True)
            if (tag == 'miss') != (j['mean_neighbours'] == 0): sys.exit('STOP hit/miss queries are not hit/miss')
        b = build_gate('s', c)
        for var, dyn in ((0, False), (1, False), (0, True), (1, True)):
            j = invoke(b, 'smallsw_%s_%s_%d%s' % (w, tag, var, 'd' if dyn else ''), ['--mode', 'real', '--sw-only', '--sw', str(var), '--sw-n', '3'] + (['--sw-dyn', '1', '1'] if dyn else ['--sw-block', '64']) + ['--k', '1', '--cap', str(c)] + common(w) + ['--warps', '1', '--blocks', '1'] + miss + ref)
            if j['sw_bad_vs_cpu']: sys.exit('STOP software walk wrong on one warp')
        print('  %s %s software v0, v5, plain and persistent: exact' % (w, tag), flush=True)


def gate(w):
    for v in UNIT: build_gate(v, WL[w]['cap'])


def configs(side, w):
    t = WL[w]['total']; ok = lambda s: 32 * s[0] * s[1] <= t
    if side == 'hw':
        out = [(v, None) for v in ('s', 'q')] + [(v, s) for v in ('sd', 'qd') for s in SHAPES if ok(s)]
    else:
        out = [((var, 'plain', b), None) for var in (0, 1) for b in (64, 128)] + [((var, 'dyn', s), s) for var in (0, 1) for s in SHAPES if ok(s)]
    return out


def run_cfg(side, w, cfg, shape, label, extra=()):
    c = WL[w]['cap']; full = common(w) + WL[w]['full'] + ['--ref', '%s/ref_%s_full.bin' % (RAW, w)]
    if side == 'hw':
        return invoke(build_gate(cfg, c), label, ['--mode', 'real'] + hflags(cfg, c, shape) + full + ['--repeat', '11'] + list(extra))
    var, kind, p = cfg
    return invoke(build_gate('s', c), label, ['--mode', 'real', '--sw-only', '--sw', str(var), '--sw-n', '11'] + (['--sw-dyn', str(p[0]), str(p[1])] if kind == 'dyn' else ['--sw-block', str(p)]) + ['--k', '1', '--cap', str(c)] + full + list(extra))


def msof(side, j): return med((j['ttu_ms'] if side == 'hw' else j['sw_ms'])[1:])


def cname(side, cfg, shape): return ('%s%s' % (cfg, '_%dx%d' % shape if shape else '')) if side == 'hw' else 'v%d_%s_%s' % (cfg[0], cfg[1], 'x'.join(map(str, cfg[2])) if cfg[1] == 'dyn' else cfg[2])


def time_(w, only=None):
    for side in ('hw', 'sw'):
        if only and side != only: continue
        for cfg, shape in configs(side, w):
            if glob.glob('%s/row_%s_%s_%s_2*.json' % (RAW, w, side, cname(side, cfg, shape))): continue   # already measured
            per = []
            for p in range(1, 4):
                W1.warm(); j = run_cfg(side, w, cfg, shape, 't_%s_%s_%s_p%d' % (w, side, cname(side, cfg, shape), p))
                per.append(msof(side, j))
                if side == 'sw' and j['sw_bad_vs_cpu']: sys.exit('STOP software wrong')
            row = dict(workload=w, side=side, cfg=cname(side, cfg, shape), ms=med(per), procs=per, queries=WL[w]['total'], wrong=0)
            with open('%s/row_%s_%s_%s_%s.json' % (RAW, w, side, row['cfg'], time.strftime('%Y%m%dT%H%M%S')), 'x') as f: json.dump(row, f)
            print('%-6s %s %-22s %.4f ms (%s) exact' % (w, side, row['cfg'], row['ms'], ' '.join('%.4f' % x for x in per)), flush=True)


def best(w, side):
    rows = [json.load(open(f)) for f in glob.glob('%s/row_%s_%s_*.json' % (RAW, w, side))]
    seen = {}
    for r in rows: seen[r['cfg']] = r   # latest file per config wins only if sorted; glob order is irrelevant for a single run
    return min(seen.values(), key=lambda r: r['ms'])


def energy(w):
    """Sustained 6 s windows: unit best, software best, the output clear alone; NVML 10 ms power samples integrated; idle power measured first."""
    res = {}
    for side in ('hw', 'sw'):
        b = best(w, side); cfg = b['cfg']
        # recover cfg objects
        cand = [(c, s) for c, s in configs(side, w) if cname(side, c, s) == cfg][0]
        idle = sampler.idle(4.0); W1.warm()
        with sampler.Sampler() as S:
            j = run_cfg(side, w, cand[0], cand[1], 'e_%s_%s_%s' % (w, side, cfg), ['--sustain', '6'] if side == 'hw' else ['--sustain-sw', '6', '--sustain-clear', '4'])
        t0, t1, n = (j['hw_sustain_t0'], j['hw_sustain_t1'], j['hw_sustain_launches']) if side == 'hw' else (j['sw_sustain_t0'], j['sw_sustain_t1'], j['sw_sustain_launches'])
        e = S.energy(t0, t1) / 1000; _, pw, u = S.window(t0, t1)
        r = dict(workload=w, side=side, cfg=cfg, launches=n, window_s=t1 - t0, J=e, W=e / (t1 - t0), idle_W=idle, gross_uJ_per_query=e * 1e6 / (n * WL[w]['total']), net_idle_uJ_per_query=(e - idle * (t1 - t0)) * 1e6 / (n * WL[w]['total']))
        if side == 'sw':
            cl = j['clear_launches']; ec = S.energy(j['clear_t0'], j['clear_t1']) / 1000
            res['clear'] = dict(launches=cl, window_s=j['clear_t1'] - j['clear_t0'], J=ec, W=ec / (j['clear_t1'] - j['clear_t0']), uJ_per_launch=ec * 1e6 / cl, uJ_per_query=ec * 1e6 / (cl * WL[w]['total']))
        res[side] = r
        print(json.dumps(r), flush=True)
    json.dump(res, open('%s/energy_%s_%s.json' % (RAW, w, time.strftime('%Y%m%dT%H%M%S')), 'x'))


if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    f = sys.argv[1]; a = sys.argv[2:]
    {'setup': setup, 'gate': lambda: gate(a[0]), 'small': lambda: small(a[0]), 'time': lambda: time_(a[0], a[1] if len(a) > 1 else None), 'energy': lambda: energy(a[0])}[f]()
