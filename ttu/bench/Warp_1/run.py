"""Warp_1 driver (predictions: model/predictions_warp_1.md). RTX 6000 Ada GPU 1, Porto 1M points, 65,536 queries. Raw files only in /dev/shm/warp1/raw (timestamped, never overwritten).
    /usr/bin/python3 run.py setup | profile | time VARIANT... | report         (each step alone, never piped; stop at the first fault)
A VARIANT is k<K><s|q>[_prof][_pf|_pfc][_dec<entries>][_dyn<warps>x<blocks>] (_dec: decoupled candidate test with a shared buffer; _pf: prefetch of the pending node; _pfc: the same with counters; s = one candidate per iteration, q = four). Every TTU run goes through ttu/rehost/rtnn_run.py (check_seq marker, stage 0 pass marker, idle GPU,
timeout -k 2 30). Each build is gated once (stage 0, 1 and 5 rounds), then one warp hit and miss, before any larger launch."""
import glob, importlib.util, json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


stagegate = load_mod('stagegate', ROOT + '/ttu/config/stagegate.py')
TOP = '/dev/shm/warp1'; RAW = TOP + '/raw'
RE = ROOT + '/ttu/rehost'; S3 = ROOT + '/ttu/harness/setup3'; WRAP = RE + '/rtnn_run.py'
VENV = os.path.expanduser('~/eoss/.venv/bin/python'); CUDA = os.path.expanduser('~/opt/cuda-12.8')
ENV = dict(os.environ, TTU_GPU='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', PATH=os.path.expanduser('~/eoss/.venv/bin') + ':' + CUDA + '/bin:' + os.environ['PATH'], LD_LIBRARY_PATH=CUDA + '/lib64', RTNN_NO_GAS='1')
med = st.median
PORTO = '/dev/shm/swhw/'
DATA = ['--load-pts', PORTO + 'pts_porto.csv', '--load-q', PORTO + 'q_porto.csv', '--r', '4.290468041290296e-06']
FULL = ['--warps', '8', '--blocks', '256']; CAP = 512


def sh(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, env=ENV, **kw)
    if p.returncode: sys.exit('STOP %s\n%s\n%s' % (' '.join(cmd), p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout


def setup():
    os.makedirs(RAW, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    sh(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + RE, '-o', TOP + '/warp_host', HERE + '/warp_host.cu', '-lcuda', '-lpthread'])
    sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + RE, '-o', TOP + '/rtnn_dev.ptx', RE + '/rtnn_dev.cu'])
    t = load_mod('tsem', ROOT + '/ttu/bench/Trav_sem/run.py')
    open(TOP + '/words.txt', 'w').write(' '.join(t.words_of('none')) + '\n')
    sh(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', ROOT + '/ttu/bench/Base_1/warm.cu'])
    print('setup done')


def warm():
    w = subprocess.run([TOP + '/warm', '2000'], env=dict(ENV, CUDA_VISIBLE_DEVICES='1'), capture_output=True, text=True, timeout=30)
    if w.returncode: sys.exit('warm failed')


def parse(v):
    m = re.fullmatch(r'k(\d+)([sq])(_prof)?(_pfc|_pf)?(?:_dec(\d+))?(?:_dyn(\d+)x(\d+))?', v); assert m, v
    return dict(k=int(m[1]), quad=m[2] == 'q', prof=bool(m[3]), pf=m[4], dec=int(m[5] or 0), dyn=m[6] is not None, dw=int(m[6] or 0), db=int(m[7] or 0))


def bflags(v):
    p = parse(v)
    return ['--k', str(p['k']), '--cap', str(CAP)] + (['--quad'] if p['quad'] else []) + (['--prof'] if p['prof'] else []) + (['--dyn'] if p['dyn'] else []) + (['--' + p['pf'][1:]] if p['pf'] else []) + (['--dec', str(p['dec'])] if p['dec'] else [])


def binname(v):   # one binary serves every persistent launch shape
    return re.sub(r'_dyn\d+x\d+', '_dyn', v)


def hflags(v, small=False):
    p = parse(v)
    shape = (['--dyn', '--dwarps', '1' if small else str(p['dw']), '--dblocks', '1' if small else str(p['db'])]) if p['dyn'] else []
    return ['--k', str(p['k']), '--cap', str(CAP)] + (['--quad'] if p['quad'] else []) + (['--prof'] if p['prof'] else []) + (['--' + p['pf'][1:]] if p['pf'] else []) + (['--dec', str(p['dec'])] if p['dec'] else []) + shape


def invoke(build, label, extra):
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip(): sys.exit('STOP: GPU not empty')
    p = subprocess.run([VENV, WRAP, build, RAW, label] + extra, capture_output=True, text=True, env=ENV, timeout=90)
    m = re.search(r'raw file (\S+)', p.stdout)
    if not m or 'exit 0' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(m[1]))
    if j.get('ttu_status') != 'no error' or j.get('unfinished') or j.get('bad_ours_vs_cpu'): sys.exit('STOP %s: %s' % (label, {x: j.get(x) for x in ('ttu_status', 'unfinished', 'bad_ours_vs_cpu')}))
    return j


def build_gate(v):
    base = TOP + '/' + binname(v)
    if os.path.exists(base + '_s1') and os.path.exists(stagegate.marker(base + '_s1')): return base + '_s1'
    for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, 1000)):
        sh([VENV, HERE + '/build_warp.py', '--stage', str(stage), '--bin', TOP + '/warp_host', '--out', base + what, '--rounds', str(rounds)] + bflags(v))
        sh([VENV, S3 + '/check_seq.py', base + what])
    h = ['--mode', 'inject'] + hflags(v, small=True) 
    if parse(v)['dyn']: h = ['--mode', 'inject'] + hflags(v, small=True)[:-4] + ['--dwarps', '2', '--dblocks', '2']   # 4 warps share 16 chunks
    data = lambda r: ['--pts', '4096', '--r', str(r), '--seed', '7', '--warps', '4', '--blocks', '4']
    cases = [(base + '_s0', [RAW, 's0_' + v] + h + data(0.9)), (base + '_s0', [RAW, 's0sel_' + v] + h + data(0.25)),
             (base + 'r5_s0', [RAW, 's0r5_' + v] + h + ['--inject-rounds', '5'] + data(0.9))]
    n = stagegate.suite(base + '_s1', cases, WRAP, env=ENV)
    print('%s: check_seq passed, stage 0 passed (%d cases)' % (v, n), flush=True)
    return base + '_s1'


def smallruns(build, v):
    out = {}
    for tag in ('hit', 'miss'):
        j = invoke(build, 'small_%s_%s' % (tag, v), ['--mode', 'real'] + hflags(v, small=True) + DATA + ['--warps', '1', '--blocks', '1'] + (['--miss'] if tag == 'miss' else []) + ['--ref', '%s/ref_%s.bin' % (RAW, tag)])
        out[tag] = j
        print('  %s one warp %s: 32 queries exact, neighbours/q %.2f sessions/q %.2f' % (v, tag, j['mean_neighbours'], j['mean_sessions']), flush=True)
    if out['hit']['mean_neighbours'] <= 0 or out['miss']['mean_neighbours'] != 0: sys.exit('STOP hit/miss queries are not hit/miss')


def full(v, label, extra=()):
    return invoke(TOP + '/' + binname(v) + '_s1', label, ['--mode', 'real'] + hflags(v) + DATA + FULL + ['--ref', RAW + '/ref_full.bin'] + list(extra))


def profile(*vs):
    for v in (vs or ['k1s_prof', 'k1q_prof', 'k8q_prof']):
        b = build_gate(v); smallruns(b, v); warm()
        j = full(v, 'profile_' + v, ['--repeat', '11'])
        summarise(v, j)


def summarise(v, j):
    import numpy as np
    W = np.array(j['warps'], np.float64)   # sm, cycles, gt start, gt end (ns), max sessions, sum sessions, max neighbours, sum neighbours
    c = W[:, 1]; end = W[:, 3].max(); start = W[:, 2]
    print('%s: kernel %.4f ms (profiled build, median of 10), %d warps on %d SMs | warp cycles min %.0f median %.0f p95 %.0f max %.0f | max/median %.2f p95/median %.2f' % (
        v, med(j['ttu_ms'][1:]), len(W), len(set(W[:, 0])), c.min(), np.median(c), np.percentile(c, 95), c.max(), c.max() / np.median(c), np.percentile(c, 95) / np.median(c)))
    print('   timer: first start to last end %.1f us | warp starts: median %.1f, last %.1f us | warp ends: median %.1f, p95 %.1f, last %.1f us' % (
        end / 1e3, np.median(start) / 1e3, start.max() / 1e3, np.median(W[:, 3]) / 1e3, np.percentile(W[:, 3], 95) / 1e3, end / 1e3))
    print('   warps still running at 50/80/90 percent of the span: %.1f / %.1f / %.1f percent' % tuple(100 * ((W[:, 3] > f * end) & (start <= f * end)).mean() for f in (0.5, 0.8, 0.9)))
    live = lambda t: ((start <= t) & (W[:, 3] > t)).sum()
    print('   resident warps at 10..90 percent of the span: ' + ' '.join(str(live(f * end)) for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)))
    print('   correlation of warp cycles with max sessions of a lane %.2f, with max neighbours %.2f | max sessions per warp: median %.0f max %.0f' % (np.corrcoef(c, W[:, 4])[0, 1], np.corrcoef(c, W[:, 6])[0, 1], np.median(W[:, 4]), W[:, 4].max()))


def time_(*vs):
    for v in vs:
        b = build_gate(v); smallruns(b, v); per = []
        for p in range(1, 4):
            warm()
            j = full(v, 'time_%s_p%d' % (v, p), ['--repeat', '11'])
            per.append(med(j['ttu_ms'][1:]))
        row = dict(v=v, ms=med(per), procs=per, sessions=j['mean_sessions'], neighbours=j['mean_neighbours'], queries=j['checked'])
        with open('%s/row_%s_%s.json' % (RAW, v, time.strftime('%Y%m%dT%H%M%S')), 'x') as f: json.dump(row, f)
        print('%s: %d queries exact | %.4f ms (%s) | sessions %.2f' % (v, row['queries'], row['ms'], ' '.join('%.4f' % x for x in per), row['sessions']), flush=True)


if __name__ == '__main__':
    f = sys.argv[1]; a = sys.argv[2:]
    {'setup': setup, 'profile': lambda: profile(*a), 'time': lambda: time_(*a)}[f]()
