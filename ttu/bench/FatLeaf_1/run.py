"""FatLeaf_1 driver (predictions: model/predictions_fatleaf.md). RTX 6000 Ada GPU 1. Raw files only in /dev/shm/fatleaf_raw (timestamped, never overwritten).
    /usr/bin/python3 run.py setup | identity | poison | cluster WORKLOAD | table WORKLOAD K | base WORKLOAD | report          (each step alone, never piped; stop at the first fault)
Every TTU run goes through ttu/rehost/rtnn_run.py (check_seq marker, stage 0 pass marker, idle GPU, timeout -k 2 30). Each build is gated once, then one warp hit and miss, before any larger launch."""
import glob, importlib.util, json, os, re, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


stagegate = load_mod('stagegate', ROOT + '/ttu/config/stagegate.py')
TOP = '/dev/shm/fatleaf'; RAW = '/dev/shm/fatleaf_raw'
RE = ROOT + '/ttu/rehost'; S3 = ROOT + '/ttu/harness/setup3'; WRAP = RE + '/rtnn_run.py'
VENV = os.path.expanduser('~/eoss/.venv/bin/python')
CUDA = os.path.expanduser('~/opt/cuda-12.8')
ENV = dict(os.environ, TTU_GPU='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', PATH=os.path.expanduser('~/eoss/.venv/bin') + ':' + CUDA + '/bin:' + os.environ['PATH'], LD_LIBRARY_PATH=CUDA + '/lib64')
med = st.median
KS = [1, 4, 8, 16, 32, 64]
PORTO = '/dev/shm/swhw/'
WORK = {
    'u262k': dict(args=['--pts', '262144', '--r', '0.020999999716877937', '--seed', '12'], warps=8, blocks=1024, cap=64),
    'u16m': dict(args=['--pts', '16000000', '--r', '0.005333667621016502', '--seed', '12'], warps=8, blocks=1024, cap=64),
    'porto': dict(args=['--load-pts', PORTO + 'pts_porto.csv', '--load-q', PORTO + 'q_porto.csv', '--r', '4.290468041290296e-06'], warps=8, blocks=256, cap=512),
}


def stamp(): return time.strftime('%Y%m%dT%H%M%S')


def sh(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, env=ENV, **kw)
    if p.returncode: sys.exit('STOP %s\n%s\n%s' % (' '.join(cmd), p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout


def setup():
    os.makedirs(TOP, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    sh(['nvcc', '-O2', '-arch=sm_89', inc, '-I' + RE, '-o', TOP + '/fat_host', HERE + '/fat_host.cu', '-lcuda', '-lpthread'])
    sh(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-I' + RE, '-o', TOP + '/rtnn_dev.ptx', RE + '/rtnn_dev.cu'])
    t = load_mod('tsem', ROOT + '/ttu/bench/Trav_sem/run.py')
    open(TOP + '/words.txt', 'w').write(' '.join(t.words_of('none')) + '\n')
    sh(['nvcc', '-O2', '-arch=sm_89', '-o', TOP + '/warm', ROOT + '/ttu/bench/Base_1/warm.cu'])
    print('setup done')


def warm():
    w = subprocess.run([TOP + '/warm', '2000'], env=dict(ENV, CUDA_VISIBLE_DEVICES='1'), capture_output=True, text=True, timeout=30)
    if w.returncode: sys.exit('warm failed')


def name(k, quad, cap, table=False, stats=False, trace=False):
    return 'k%d%s_c%d%s%s%s' % (k, 'q' if quad else 's', cap, '_tab' if table else '', '_st' if stats else '', '_tr' if trace else '')


def flags(k, quad, cap, table=False, stats=False, trace=False):
    return ['--k', str(k), '--cap', str(cap)] + (['--quad'] if quad else []) + (['--table'] if table else []) + (['--stats'] if stats else []) + (['--trace'] if trace else [])


def hostflags(k, quad, cap, table=False, stats=False, trace=False):
    return flags(k, quad, cap, table, stats, trace)


def build_gate(k, quad, cap, table=False, stats=False, trace=False):
    """stage 0 (1 and 5 rounds) and stage 1 build, check_seq on all three, then the stage 0 cases (inject): every cluster point within r (counts above cap) and a selective r. Returns the stage 1 path."""
    base = TOP + '/' + name(k, quad, cap, table, stats, trace)
    if os.path.exists(base + '_s1') and os.path.exists(stagegate.marker(base + '_s1')): return base + '_s1'
    rounds1 = 64 if trace else 1000
    for what, stage, rounds in (('_s0', 0, 1), ('r5_s0', 0, 5), ('_s1', 1, rounds1)):
        sh([VENV, HERE + '/build_fat.py', '--stage', str(stage), '--bin', TOP + '/fat_host', '--out', base + what, '--rounds', str(rounds)] + flags(k, quad, cap, table, stats, trace))
        sh([VENV, S3 + '/check_seq.py', base + what])
    h = ['--mode', 'inject'] + hostflags(k, quad, cap, table, stats, trace)
    data = lambda r: ['--pts', '4096', '--r', str(r), '--seed', '7', '--warps', '4', '--blocks', '4']
    cases = [(base + '_s0', [RAW, 's0_' + os.path.basename(base)] + h + data(0.9)), (base + '_s0', [RAW, 's0sel_' + os.path.basename(base)] + h + data(0.25)),
             (base + 'r5_s0', [RAW, 's0r5_' + os.path.basename(base)] + h + ['--inject-rounds', '5'] + data(0.9))]
    os.environ['RTNN_NO_GAS'] = '1'
    n = stagegate.suite(base + '_s1', cases, WRAP, env=dict(ENV, RTNN_NO_GAS='1'))
    print('%s: check_seq passed, stage 0 passed (%d cases)' % (os.path.basename(base), n), flush=True)
    return base + '_s1'


def invoke(build, label, extra, dump=False):
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip(): sys.exit('STOP: GPU not empty')
    env = dict(ENV)
    if not dump: env['RTNN_NO_GAS'] = '1'
    p = subprocess.run([VENV, WRAP, build, RAW, label] + extra, capture_output=True, text=True, env=env, timeout=90)
    m = re.search(r'raw file (\S+)', p.stdout)
    if not m or 'exit 0' not in p.stdout: sys.exit('STOP %s:\n%s\n%s' % (label, p.stdout[-3000:], p.stderr[-2000:]))
    j = json.load(open(m[1]))
    if j.get('ttu_status') != 'no error' or j.get('unfinished') or j.get('bad_ours_vs_cpu') or j.get('bad_poison'): sys.exit('STOP %s: %s' % (label, {x: j.get(x) for x in ('ttu_status', 'unfinished', 'bad_ours_vs_cpu', 'bad_poison')}))
    return j


def wargs(w, hostk, small=None):
    d = WORK[w]
    a = list(d['args'])
    if small: return a + ['--warps', '1', '--blocks', '1'] + (['--miss'] if small == 'miss' else []) + ['--ref', '%s/ref_%s_%s.bin' % (RAW, w, small)]
    return a + ['--warps', str(d['warps']), '--blocks', str(d['blocks']), '--ref', '%s/ref_%s_full.bin' % (RAW, w)]


def smallruns(build, w, k, quad, cap, table=False, stats=False, extra=()):
    h = ['--mode', 'real'] + hostflags(k, quad, cap, table, stats) + list(extra)
    out = {}
    for tag in ('hit', 'miss'):
        j = invoke(build, 'small_%s_%s_%s' % (tag, w, os.path.basename(build)), h + wargs(w, k, tag))
        out[tag] = j
        print('  %s %s one warp %s: 32 queries exact, neighbours/q %.2f sessions/q %.2f' % (w, os.path.basename(build), tag, j['mean_neighbours'], j['mean_sessions']), flush=True)
    if out['hit']['mean_neighbours'] <= 0 or out['miss']['mean_neighbours'] != 0: sys.exit('STOP hit/miss queries are not hit/miss')


def identity():
    """build_fat at K = 1 must equal ttu/rehost/build_rtnn.py's --fix 3 --sched [--quad] --timing build of the same host, byte for byte."""
    for quad in (False, True):
        for stage in (0, 1):
            a, b = TOP + '/id_rtnn_%d_%d' % (quad, stage), TOP + '/id_fat_%d_%d' % (quad, stage)
            sh([VENV, RE + '/build_rtnn.py', '--stage', str(stage), '--bin', TOP + '/fat_host', '--out', a, '--rounds', '1000', '--timing', '--fix', '3', '--sched'] + (['--quad'] if quad else []))
            sh([VENV, HERE + '/build_fat.py', '--stage', str(stage), '--bin', TOP + '/fat_host', '--out', b, '--rounds', '1000'] + (['--quad'] if quad else []))
            same = open(a, 'rb').read() == open(b, 'rb').read()
            print('quad %d stage %d: build_fat K=1 equals build_rtnn: %s (%s)' % (quad, stage, same, stagegate.sha(b)[:12]))
            if not same: sys.exit('STOP builds differ')


def poison():
    """Task 1: trace build (22 answer registers per session), K = 1 tree and a K = 8 cluster tree, records overwritten. One warp hit and miss first."""
    for k in (1, 8):
        b = build_gate(k, False, 64, trace=True)
        for tag, shape in (('hit', ['--warps', '1', '--blocks', '1']), ('miss', ['--warps', '1', '--blocks', '1', '--miss']), ('hit8w', ['--warps', '8', '--blocks', '4'])):
            data = ['--pts', '4096', '--r', '0.08', '--seed', '7'] + shape
            h = ['--mode', 'real'] + hostflags(k, False, 64, trace=True) + data
            invoke(b, 'poison_plain_%d_%s' % (k, tag), h, dump=True)
            j = invoke(b, 'poison_%d_%s' % (k, tag), h + ['--poison'], dump=True)
            print('K %d %s: %d records poisoned patterns, GAS bytes changed outside records %d, records not written %d' % (k, tag, j['clusters'], j['gas_bytes_changed_outside_records'], j['records_not_written']))
            for p in j['poison_phases']:
                print('   %-12s records equal to original %5d | bad %d | sessions %.3f | candidate answers %d | trace words %d, differing %d' % (p['pattern'], p['records_equal_original'], p['bad_vs_cpu'], p['sessions'], p['candidate_answers'], p['trace_words'], p['trace_words_differing_from_first']), flush=True)


def one_config(w, k, quad, table=False, procs=3, reps=11):
    cap = WORK[w]['cap']
    sb = build_gate(k, quad, cap, table, stats=True)
    smallruns(sb, w, k, quad, cap, table, stats=True)
    warm()
    s = invoke(sb, 'stats_%s_%s' % (w, os.path.basename(sb)), ['--mode', 'real'] + hostflags(k, quad, cap, table, True) + wargs(w, k), dump=True)
    tb = build_gate(k, quad, cap, table)
    smallruns(tb, w, k, quad, cap, table)
    per = []
    for p in range(1, procs + 1):
        warm()
        j = invoke(tb, 'time_%s_%s_p%d' % (w, os.path.basename(tb), p), ['--mode', 'real', '--repeat', str(reps)] + hostflags(k, quad, cap, table) + wargs(w, k))
        per.append(med(j['ttu_ms'][1:]))
        if j['mean_sessions'] != s['mean_sessions']: print('  note: sessions differ between stats and timing builds %.4f %.4f' % (s['mean_sessions'], j['mean_sessions']))
    row = dict(w=w, K=k, quad=quad, table=table, ms=med(per), ms_procs=per, gas_MB=s['gas_size'] / 1e6, table_MB=s['table_bytes'] / 1e6, sessions=s['mean_sessions'], candidates=s['mean_candidates'], cluster_hits=s['mean_candidates'] / k,
               neighbours=s['mean_neighbours'], max_neighbours=s['max_neighbours'], queries=s['checked'])
    with open('%s/row_%s_%s_%s.json' % (RAW, w, os.path.basename(tb), stamp()), 'x') as f: json.dump(row, f)
    print('%s K %2d %-5s%s: %d queries exact | %.4f ms (%s) | GAS %.1f MB | sessions %.2f cluster hits %.2f candidates %.2f neighbours %.2f' % (
        w, k, 'quad' if quad else 'sched', ' table' if table else '', s['checked'], row['ms'], ' '.join('%.4f' % x for x in per), row['gas_MB'], row['sessions'], row['cluster_hits'], row['candidates'], row['neighbours']), flush=True)
    return row


def cluster(w, ks=None, kinds=(False, True)):
    for k in (ks or KS):
        for quad in kinds:
            one_config(w, int(k), quad)


def table(w, k):
    one_config(w, int(k), int(k) >= 4, table=True)


def base(w):
    """OptiX's launch, the software walk of OptiX's own tree (variant 0) and the F719 rehost kernel (rtnn_host, builds of SwScale_1 / SwHw_1 with their stage 0 markers) on the same input, unsorted points,
    one process each of 3, warm median of 10. K = 1 only: neither OptiX's intersection program nor the software walk knows clusters. One warp hit and miss first."""
    cap = WORK[w]['cap']
    b = '/dev/shm/swhw/rad_porto_s1' if w == 'porto' else '/dev/shm/swscale/rad_sched_s1'
    d = WORK[w]; a = list(d['args']) + (['--nocpu'] if w == 'porto' else [])
    h = ['--mode', 'real', '--stats-only', '--recpts', '--compact'] + (['--cap', str(cap)] if cap != 64 else [])
    small = ['--warps', '1', '--blocks', '1']
    invoke(b, 'base_small_hit_' + w, h + a + small)
    if w != 'porto': invoke(b, 'base_small_miss_' + w, h + a[:a.index('--r')] + ['--r', '1e-9'] + a[a.index('--r') + 2:] + small)
    per = []
    for p in range(1, 4):
        warm()
        j = invoke(b, 'base_time_%s_p%d' % (w, p), h + ['--repeat', '11', '--optix-repeat', '11', '--sw', '11'] + ([] if w == 'porto' else ['--sw-variant', '0']) + a + ['--warps', str(d['warps']), '--blocks', str(d['blocks'])])
        if j['bad_ours_vs_optix'] or j['sw_bad_vs_optix'] or j['sw_overflow'] or j['capped_queries']: sys.exit('STOP wrong')
        per.append(dict(ttu=med(j['ttu_ms'][1:]), optix=med(j['optix_ms'][1:]), sw=med(j['sw_ms'][1:]), gas_MB=j['gas_size'] / 1e6, sessions=j['mean_sessions']))
        print(w, p, per[-1], flush=True)
    row = dict(w=w, ttu=med(x['ttu'] for x in per), optix=med(x['optix'] for x in per), sw=med(x['sw'] for x in per), procs=per)
    with open('%s/base_%s_%s.json' % (RAW, w, stamp()), 'x') as f: json.dump(row, f)
    print('%s baseline (unsorted points): rehost K=1 %.4f ms | OptiX %.4f ms | software walk %.4f ms' % (w, row['ttu'], row['optix'], row['sw']))


def rows():
    out = {}
    for fn in sorted(glob.glob(RAW + '/row_*.json')):
        r = json.load(open(fn)); out[(r['w'], r['K'], r['quad'], r['table'])] = r
    return out


def report():
    R = rows()
    for w in WORK:
        base = R.get((w, 1, False, False))
        if not base: continue
        print('\n%s (RTX 6000 Ada GPU 1, %d queries; speedup against K=1 sched %.4f ms)' % (w, base['queries'], base['ms']))
        print('| K | loop | record read | GAS MB | sessions/q | cluster hits/q | candidates/q | neighbors/q | ms | speedup |')
        for key in sorted(k for k in R if k[0] == w):
            r = R[key]
            print('| %d | %s | %s | %.1f | %.2f | %.2f | %.1f | %.2f | %.4f | %.2f |' % (r['K'], 'quad' if r['quad'] else 'sched', 'yes' if r['table'] else 'no', r['gas_MB'], r['sessions'], r['cluster_hits'], r['candidates'], r['neighbours'], r['ms'], base['ms'] / r['ms']))


if __name__ == '__main__':
    f = sys.argv[1]; a = sys.argv[2:]
    {'base': lambda: base(*a), 'setup': setup, 'identity': identity, 'poison': poison, 'cluster': lambda: cluster(*a), 'table': lambda: table(*a), 'report': report}[f]()
